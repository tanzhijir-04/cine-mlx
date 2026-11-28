use crate::native_bridge::{cstr_buf, get_live_gpu_stats};
use serde::Serialize;
use std::sync::Mutex;
use sysinfo::{Pid, ProcessesToUpdate, System};

#[derive(Debug, Clone, Serialize)]
pub struct ResourceSnapshot {
    pub cpu_percent: f32,
    pub cpu_cores: usize,
    pub per_core_cpu: Vec<f32>,
    pub cpu_brand: String,
    pub mem_used_gb: f64,
    pub mem_total_gb: f64,
    pub mem_percent: f64,
    pub app_rss_mb: f64,
    pub mlx_active_mb: f64,
    pub mlx_peak_mb: f64,
    pub mlx_cache_mb: f64,
    pub gpu_working_set_gb: f64,
    pub gpu_name: String,
    pub mlx_version: String,
    pub is_exporting: bool,
    pub is_paused: bool,
    pub export_fps: f64,
    pub frames_done: u32,
    pub frames_total: u32,
    pub active_downloads: usize,
}

pub struct ResourceMonitor {
    sys: Mutex<System>,
    pid: Pid,
}

impl ResourceMonitor {
    pub fn new() -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_all();
        sys.refresh_memory();
        Self {
            sys: Mutex::new(sys),
            pid: Pid::from_u32(std::process::id()),
        }
    }

    pub fn snapshot(&self, active_downloads: usize) -> ResourceSnapshot {
        let gpu = get_live_gpu_stats();
        let mut sys = self.sys.lock().unwrap();
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        sys.refresh_processes(ProcessesToUpdate::Some(&[self.pid]), false);

        let cpu_percent = sys.global_cpu_usage();
        let per_core_cpu: Vec<f32> = sys.cpus().iter().map(|c| c.cpu_usage()).collect();
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Apple Silicon".to_string());

        let mem_total_gb = sys.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
        let mem_used_gb = sys.used_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
        let mem_percent = if mem_total_gb > 0.0 {
            (mem_used_gb / mem_total_gb) * 100.0
        } else {
            0.0
        };

        let app_rss_mb = sys
            .process(self.pid)
            .map(|p| p.memory() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);

        ResourceSnapshot {
            cpu_percent,
            cpu_cores: per_core_cpu.len(),
            per_core_cpu,
            cpu_brand,
            mem_used_gb,
            mem_total_gb,
            mem_percent,
            app_rss_mb,
            mlx_active_mb: gpu.mlx_active_mb,
            mlx_peak_mb: gpu.mlx_peak_mb,
            mlx_cache_mb: gpu.mlx_cache_mb,
            gpu_working_set_gb: gpu.gpu_working_set_gb,
            gpu_name: cstr_buf(&gpu.gpu_name),
            mlx_version: cstr_buf(&gpu.mlx_version),
            is_exporting: gpu.is_exporting != 0,
            is_paused: gpu.is_paused != 0,
            export_fps: gpu.current_fps,
            frames_done: gpu.frames_done,
            frames_total: gpu.frames_total,
            active_downloads,
        }
    }
}
