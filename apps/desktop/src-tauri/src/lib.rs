mod models;
mod monitor;
mod native_bridge;
mod updater;

use models::{DownloadManager, ModelInfo, delete_model_weights, list_model_catalog, model_weight_path};
use monitor::{ResourceMonitor, ResourceSnapshot};
use native_bridge::{
    ExportRequest, MediaMetadata, PreviewRequest, clear_cache, execute_native_export,
    execute_native_preview_binary, probe_media_file, request_cancel, set_paused,
    shutdown_and_release_all,
};
use updater::{UpdateCheckResult, check_for_updates, download_and_install_update};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State, WindowEvent};

struct AppState {
    downloads: Arc<DownloadManager>,
    monitor: Arc<ResourceMonitor>,
    update_cancel: Arc<AtomicBool>,
}

#[tauri::command]
fn get_system_resources(state: State<'_, AppState>) -> ResourceSnapshot {
    state.monitor.snapshot(state.downloads.active_count())
}

#[tauri::command]
fn clear_mlx_cache() -> Result<(), String> {
    clear_cache();
    Ok(())
}

#[tauri::command]
fn list_models() -> Vec<ModelInfo> {
    list_model_catalog()
}

#[tauri::command]
async fn download_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model_id: String,
    threads: Option<usize>,
) -> Result<String, String> {
    let mgr = state.downloads.clone();
    let n_threads = threads.unwrap_or(8).clamp(1, 16);
    mgr.download_multithreaded(app, model_id, n_threads)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn cancel_model_download(state: State<'_, AppState>, model_id: String) -> Result<(), String> {
    state.downloads.cancel(&model_id);
    Ok(())
}

#[tauri::command]
fn delete_model(model_id: String) -> Result<(), String> {
    delete_model_weights(&model_id).map_err(|e| e.to_string())
}

#[tauri::command]
fn probe_media(path: String) -> Result<MediaMetadata, String> {
    probe_media_file(Path::new(&path)).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_sample_video_path() -> Option<String> {
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../samples/test_480p_24fps_rec709.mp4"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../samples/test_1s_480p.mp4"),
    ];
    for c in candidates {
        if c.exists() {
            if let Ok(abs) = c.canonicalize() {
                return Some(abs.to_string_lossy().into_owned());
            }
        }
    }
    None
}

#[tauri::command]
async fn render_preview_frame(mut req: PreviewRequest) -> Result<tauri::ipc::Response, String> {
    if req.weights_path.is_none() && req.model_id != "metal-fast" {
        let p = model_weight_path(&req.model_id);
        if p.exists() {
            req.weights_path = Some(p.to_string_lossy().into_owned());
        }
    }
    if req.itm_weights_path.is_none() {
        let itm_id = req.itm_model_id.as_deref().unwrap_or("gmnet-realworld");
        let p = model_weight_path(itm_id);
        if p.exists() {
            req.itm_weights_path = Some(p.to_string_lossy().into_owned());
        }
    }
    let bytes = tokio::task::spawn_blocking(move || execute_native_preview_binary(req))
        .await
        .map_err(|e| format!("预览线程异常：{e}"))?
        .map_err(|e| e.to_string())?;
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
async fn start_export(app: AppHandle, mut req: ExportRequest) -> Result<(), String> {
    if req.weights_path.is_none() && req.model_id != "metal-fast" {
        let p = model_weight_path(&req.model_id);
        if p.exists() {
            req.weights_path = Some(p.to_string_lossy().into_owned());
        } else {
            let fallback = model_weight_path("realesrgan-general-x4v3");
            if fallback.exists() && req.model_id.starts_with("realesrgan") {
                req.weights_path = Some(fallback.to_string_lossy().into_owned());
            }
        }
    }
    if req.itm_weights_path.is_none() {
        let itm_id = req.itm_model_id.as_deref().unwrap_or("gmnet-realworld");
        let p = model_weight_path(itm_id);
        if p.exists() {
            req.itm_weights_path = Some(p.to_string_lossy().into_owned());
        }
    }

    let app_clone = app.clone();
    tokio::task::spawn_blocking(move || {
        let res = execute_native_export(app_clone.clone(), req);
        let _ = app_clone.emit("export-finished", res);
    });
    Ok(())
}

#[tauri::command]
fn pause_export(paused: bool) -> Result<(), String> {
    set_paused(paused);
    Ok(())
}

#[tauri::command]
fn cancel_export() -> Result<(), String> {
    request_cancel();
    Ok(())
}

#[tauri::command]
fn reveal_in_finder(path: String) -> Result<(), String> {
    Command::new("open")
        .args(["-R", &path])
        .spawn()
        .map_err(|e| format!("无法打开访达：{e}"))?;
    Ok(())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err("仅支持打开 http/https 链接".to_string());
    }
    Command::new("open")
        .arg(&url)
        .spawn()
        .map_err(|e| format!("无法打开浏览器：{e}"))?;
    Ok(())
}

#[tauri::command]
async fn check_app_update() -> Result<UpdateCheckResult, String> {
    check_for_updates().await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn start_app_update(
    app: AppHandle,
    state: State<'_, AppState>,
    dmg_url: String,
    version: String,
) -> Result<(), String> {
    state.update_cancel.store(false, Ordering::SeqCst);
    let cancel = state.update_cancel.clone();
    let app_for_task = app.clone();
    let should_exit = download_and_install_update(app_for_task, dmg_url, version, cancel)
        .await
        .map_err(|e| e.to_string())?;
    if should_exit {
        // Give frontend 350ms to render "relaunching" before releasing GPU/MLX & exiting cleanly
        let app_exit = app.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(350)).await;
            shutdown_and_release_all();
            app_exit.exit(0);
        });
    }
    Ok(())
}

#[tauri::command]
fn cancel_app_update(state: State<'_, AppState>) -> Result<(), String> {
    state.update_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let state = AppState {
        downloads: Arc::new(DownloadManager::new()),
        monitor: Arc::new(ResourceMonitor::new()),
        update_cancel: Arc::new(AtomicBool::new(false)),
    };

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { .. } = event {
                let app_handle = window.app_handle();
                if let Some(st) = app_handle.try_state::<AppState>() {
                    st.downloads.cancel_all();
                }
                shutdown_and_release_all();
                // Immediately quit process on macOS when main window closes so 100% of CPU/RAM/GPU is freed
                app_handle.exit(0);
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_system_resources,
            clear_mlx_cache,
            list_models,
            download_model,
            cancel_model_download,
            delete_model,
            probe_media,
            get_sample_video_path,
            render_preview_frame,
            start_export,
            pause_export,
            cancel_export,
            reveal_in_finder,
            open_external_url,
            check_app_update,
            start_app_update,
            cancel_app_update,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Cine-Upscale desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(st) = app_handle.try_state::<AppState>() {
                st.downloads.cancel_all();
            }
            shutdown_and_release_all();
        }
    });
}
