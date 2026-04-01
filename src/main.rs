use font8x8::{UnicodeFonts, BASIC_FONTS};
use minifb::{Key, MouseButton, MouseMode, Window, WindowOptions};
use rusttype::{point, Font, Scale};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const MEMORY_SIZE: usize = 64 * 1024 * 1024; // 64MB to support up to 4K / fluid resolutions
const FB_OFFSET: usize = 0x100000; // Move FB to 1MB mark
const KBD_OFFSET: usize = MEMORY_SIZE - 0x100; // Keyboard MMIO: [char, key_down]
const SYS_INFO_OFFSET: usize = MEMORY_SIZE - 0x80; // System status MMIO region
const DEFAULT_WIDTH: usize = 1920;
const DEFAULT_HEIGHT: usize = 1080;
const SPLASH_DURATION: Duration = Duration::from_secs(3);
const CPU_USAGE_SAMPLE_INTERVAL: Duration = Duration::from_secs(2);
const JDOS_TARGET_FPS: f32 = 60.0;
const MAX_TERMINAL_HISTORY: usize = 120;
const MAX_INPUT_LEN: usize = 96;
const MAX_HOST_WINDOW_WIDTH_STD: usize = 1920;
const MAX_HOST_WINDOW_HEIGHT_STD: usize = 1080;
const MAX_HOST_WINDOW_WIDTH_RETINA: usize = 1512;
const MAX_HOST_WINDOW_HEIGHT_RETINA: usize = 982;
const UI_FONT_SCALE_DEFAULT: usize = 100;
const UI_FONT_SCALE_MIN: usize = 70;
const UI_FONT_SCALE_MAX: usize = 180;
const UI_LETTER_SPACING_DEFAULT: i32 = -1;
const UI_LETTER_SPACING_MIN: i32 = -3;
const UI_LETTER_SPACING_MAX: i32 = 8;
const UI_SETTINGS_ANIM_EASING: f32 = 0.20;
const FILE_BROWSER_ROW_HEIGHT: usize = 28;
const REAL_DOOM_DIR: &str = "rust-doom";
const DOOM_SHAREWARE_WAD_URL: &str =
    "http://distro.ibiblio.org/pub/linux/distributions/slitaz/sources/packages/d/doom1.wad";
#[cfg(target_os = "macos")]
const DOOM_DEFAULT_RESOLUTION: (usize, usize) = (1280, 720);
#[cfg(not(target_os = "macos"))]
const DOOM_DEFAULT_RESOLUTION: (usize, usize) = (1920, 1080);
const JETBRAINS_FONT_PATHS: [&str; 6] = [
    "/Users/pjirawat/Downloads/_VSCode/jd_os_vm/JetBrainsMono-Regular.ttf",
    "assets/fonts/JetBrainsMono-Regular.ttf",
    "JetBrainsMono-Regular.ttf",
    "/Library/Fonts/JetBrainsMono-Regular.ttf",
    "/System/Library/Fonts/Supplemental/JetBrainsMono-Regular.ttf",
    "/System/Library/Fonts/JetBrainsMono-Regular.ttf",
];

// Custom ISA Opcodes
const OP_HLT: u8 = 0x00; // Halt
const OP_LDI: u8 = 0x01; // Load Immediate 24-bit: LDI reg, [imm 24]
const OP_STR: u8 = 0x02; // Store: STR val_reg, addr_reg
const OP_ADD: u8 = 0x03; // Add: ADD dest_reg, src1_reg, src2_reg

struct CPU {
    registers: [u32; 8],
    pc: u32,
    memory: Vec<u8>,
}

enum ShellAction {
    None,
    SetResolution(usize, usize),
    Shutdown,
    Restart,
    RunAndSuspend(std::process::Child),
}

#[derive(Clone)]
struct JdosMetrics {
    cpu_percent: u8,
    cpu_active_cores: usize,
    cpu_total_cores: usize,
    ram_used_bytes: u64,
    ram_total_bytes: u64,
}

impl JdosMetrics {
    fn ram_percent(&self) -> u8 {
        if self.ram_total_bytes == 0 {
            0
        } else {
            ((self.ram_used_bytes as f64 / self.ram_total_bytes as f64) * 100.0)
                .round()
                .clamp(0.0, 100.0) as u8
        }
    }
}

fn bytes_to_gib(bytes: u64) -> f32 {
    bytes as f32 / (1024.0 * 1024.0 * 1024.0)
}

fn average_duration(total: Duration, samples: u32) -> Duration {
    if samples == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs_f64(total.as_secs_f64() / samples as f64)
    }
}

fn jdos_cpu_percent_from_busy_frame(avg_busy_frame: Duration) -> u8 {
    let frame_budget_ms = 1000.0 / JDOS_TARGET_FPS;
    let busy_ms = avg_busy_frame.as_secs_f32() * 1000.0;
    ((busy_ms / frame_budget_ms) * 100.0)
        .round()
        .clamp(0.0, 100.0) as u8
}

fn estimate_terminal_heap_bytes(terminal: &TerminalState) -> u64 {
    let mut bytes = 0u64;

    bytes += terminal.input.len() as u64;
    bytes += terminal.user.len() as u64;
    bytes += terminal.cwd.len() as u64;
    bytes += terminal.home.len() as u64;
    bytes += terminal.default_editor.len() as u64;

    for line in &terminal.lines {
        bytes += line.len() as u64;
    }
    for cmd in &terminal.command_history {
        bytes += cmd.len() as u64;
    }
    for dir in &terminal.fs.dirs {
        bytes += dir.len() as u64;
    }
    for (path, contents) in &terminal.fs.files {
        bytes += (path.len() + contents.len()) as u64;
    }
    if let Some(vim) = &terminal.vim {
        bytes += (vim.file_path.len() + vim.buffer.len()) as u64;
    }

    bytes
}

fn estimate_jdos_ram_usage_bytes(
    terminal: &TerminalState,
    display_width: usize,
    display_height: usize,
    guest_program_len: usize,
) -> u64 {
    let framebuffer_bytes = display_width
        .checked_mul(display_height)
        .and_then(|px| px.checked_mul(4))
        .unwrap_or(0) as u64;
    let code_bytes = guest_program_len as u64;
    let mmio_bytes = (MEMORY_SIZE - KBD_OFFSET) as u64;
    let terminal_heap_bytes = estimate_terminal_heap_bytes(terminal);
    let runtime_overhead_bytes = 512 * 1024u64;

    (framebuffer_bytes
        + code_bytes
        + mmio_bytes
        + terminal_heap_bytes
        + runtime_overhead_bytes)
        .min(MEMORY_SIZE as u64)
}

fn sample_jdos_metrics(
    cpu_percent: u8,
    terminal: &TerminalState,
    display_width: usize,
    display_height: usize,
    guest_program_len: usize,
) -> JdosMetrics {
    let ram_total_bytes = MEMORY_SIZE as u64;
    let ram_used_bytes = estimate_jdos_ram_usage_bytes(
        terminal,
        display_width,
        display_height,
        guest_program_len,
    );

    JdosMetrics {
        cpu_percent,
        cpu_active_cores: if cpu_percent >= 1 { 1 } else { 0 },
        cpu_total_cores: 1,
        ram_used_bytes,
        ram_total_bytes,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SidebarTab {
    Term,
    System,
    Files,
}

impl SidebarTab {
    fn all() -> [Self; 3] {
        [Self::Term, Self::System, Self::Files]
    }

    fn label(self) -> &'static str {
        match self {
            Self::Term => "TERM",
            Self::System => "SYSTEM",
            Self::Files => "FILES",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Term => "JDOS Terminal",
            Self::System => "JDOS System",
            Self::Files => "JDOS Files",
        }
    }
}

#[allow(dead_code)]
struct VimSession {
    file_path: String,
    buffer: String,
    dirty: bool,
}

struct VirtualFs {
    dirs: HashSet<String>,
    files: HashMap<String, String>,
}

fn default_ui_font_scale() -> usize {
    UI_FONT_SCALE_DEFAULT
}

fn default_ui_letter_spacing() -> i32 {
    UI_LETTER_SPACING_DEFAULT
}

#[derive(Serialize, Deserialize, Clone, Copy)]
struct DisplaySettings {
    current_resolution: (usize, usize),
    #[serde(default = "default_ui_font_scale")]
    ui_font_scale_percent: usize,
    #[serde(default = "default_ui_letter_spacing")]
    ui_letter_spacing: i32,
}

const DISPLAY_SETTINGS_FILE: &str = ".jdos_display_settings.json";
const CURSOR_HOLD_DELAY_FRAMES: usize = 14;
const CURSOR_HOLD_REPEAT_FRAMES: usize = 3;

#[derive(Serialize, Deserialize)]
struct VirtualFsState {
    dirs: Vec<String>,
    files: HashMap<String, String>,
}

impl VirtualFs {
    const STATE_FILE: &'static str = ".jdos_home_partition.json";

    fn new() -> Self {
        let mut dirs = HashSet::new();
        for path in [
            "/",
            "/bin",
            "/etc",
            "/tmp",
            "/home",
            "/home/jdos",
            "/home/jdos/Desktop",
            "/home/jdos/Documents",
        ] {
            dirs.insert(path.to_string());
        }

        let mut files = HashMap::new();
        files.insert(
            "/home/jdos/readme.txt".to_string(),
            "Welcome to JDOS. This is your home partition.".to_string(),
        );
        files.insert(
            "/etc/os-release".to_string(),
            "NAME=JDOS\nVERSION=0.1.0\nID=jdos".to_string(),
        );

        Self { dirs, files }
    }

    fn load_or_default() -> Self {
        let mut fs_state = Self::new();
        if let Ok(raw) = fs::read_to_string(Self::STATE_FILE) {
            if let Ok(decoded) = serde_json::from_str::<VirtualFsState>(&raw) {
                fs_state.dirs = decoded.dirs.into_iter().collect();
                fs_state.files = decoded.files;
            }
        }

        fs_state.ensure_required_layout();
        let _ = fs_state.persist();
        fs_state
    }

    fn persist(&self) -> Result<(), String> {
        let mut dirs: Vec<String> = self.dirs.iter().cloned().collect();
        dirs.sort_unstable();
        let state = VirtualFsState {
            dirs,
            files: self.files.clone(),
        };

        let serialized = serde_json::to_string_pretty(&state)
            .map_err(|e| format!("persist: serialize filesystem failed: {}", e))?;
        fs::write(Self::STATE_FILE, serialized)
            .map_err(|e| format!("persist: write filesystem failed: {}", e))
    }

    fn ensure_required_layout(&mut self) {
        for path in [
            "/",
            "/bin",
            "/etc",
            "/tmp",
            "/home",
            "/home/jdos",
            "/home/jdos/Desktop",
            "/home/jdos/Documents",
        ] {
            self.dirs.insert(path.to_string());
        }

        self.files.entry("/etc/os-release".to_string()).or_insert_with(|| {
            "NAME=JDOS\nVERSION=0.1.0\nID=jdos".to_string()
        });
        self.files
            .entry("/home/jdos/readme.txt".to_string())
            .or_insert_with(|| "Welcome to JDOS. This is your home partition.".to_string());
    }

    fn home_path() -> &'static str {
        "/home/jdos"
    }

    fn normalize_path(cwd: &str, raw: &str) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if !raw.starts_with('/') {
            for seg in cwd.split('/') {
                if !seg.is_empty() {
                    parts.push(seg);
                }
            }
        }

        for seg in raw.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                _ => parts.push(seg),
            }
        }

        if parts.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", parts.join("/"))
        }
    }

    fn parent_of(path: &str) -> String {
        if path == "/" {
            return "/".to_string();
        }

        match path.rfind('/') {
            Some(0) | None => "/".to_string(),
            Some(idx) => path[..idx].to_string(),
        }
    }

    fn basename(path: &str) -> String {
        if path == "/" {
            return "/".to_string();
        }
        path.rsplit('/').next().unwrap_or(path).to_string()
    }

    fn is_dir(&self, path: &str) -> bool {
        self.dirs.contains(path)
    }

    fn is_file(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }

    fn list_dir(&self, path: &str) -> Result<Vec<String>, String> {
        if !self.is_dir(path) {
            return Err(format!("ls: {}: No such directory", path));
        }

        let mut items: Vec<String> = Vec::new();

        for dir in &self.dirs {
            if dir == path || dir == "/" {
                continue;
            }
            if Self::parent_of(dir) == path {
                items.push(format!("{}/", Self::basename(dir)));
            }
        }

        for file in self.files.keys() {
            if Self::parent_of(file) == path {
                items.push(Self::basename(file));
            }
        }

        items.sort_unstable();
        Ok(items)
    }

    fn mkdir(&mut self, path: &str) -> Result<(), String> {
        if self.is_dir(path) || self.is_file(path) {
            return Err(format!("mkdir: {}: File exists", path));
        }

        let parent = Self::parent_of(path);
        if !self.is_dir(&parent) {
            return Err(format!("mkdir: {}: No such parent directory", parent));
        }

        self.dirs.insert(path.to_string());
        Ok(())
    }

    fn touch(&mut self, path: &str) -> Result<(), String> {
        if self.is_dir(path) {
            return Err(format!("touch: {}: Is a directory", path));
        }

        let parent = Self::parent_of(path);
        if !self.is_dir(&parent) {
            return Err(format!("touch: {}: No such parent directory", parent));
        }

        self.files.entry(path.to_string()).or_default();
        Ok(())
    }

    fn read_file(&self, path: &str) -> Result<String, String> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| format!("cat: {}: No such file", path))
    }

    fn write_file(&mut self, path: &str, contents: &str) -> Result<(), String> {
        if self.is_dir(path) {
            return Err(format!("write: {}: Is a directory", path));
        }

        let parent = Self::parent_of(path);
        if !self.is_dir(&parent) {
            return Err(format!("write: {}: No such parent directory", parent));
        }

        self.files.insert(path.to_string(), contents.to_string());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), String> {
        if self.is_file(path) {
            self.files.remove(path);
            return Ok(());
        }

        if self.is_dir(path) {
            if path == "/" || path == "/home" || path == Self::home_path() {
                return Err(format!("rm: {}: Protected directory", path));
            }

            let has_child_dir = self
                .dirs
                .iter()
                .any(|d| d != path && Self::parent_of(d) == path);
            let has_child_file = self.files.keys().any(|f| Self::parent_of(f) == path);
            if has_child_dir || has_child_file {
                return Err(format!("rm: {}: Directory not empty", path));
            }

            self.dirs.remove(path);
            return Ok(());
        }

        Err(format!("rm: {}: No such file or directory", path))
    }

    fn copy_file(&mut self, src: &str, dst: &str) -> Result<(), String> {
        let data = self
            .files
            .get(src)
            .cloned()
            .ok_or_else(|| format!("cp: {}: No such file", src))?;

        let parent = Self::parent_of(dst);
        if !self.is_dir(&parent) {
            return Err(format!("cp: {}: No such parent directory", parent));
        }
        if self.is_dir(dst) {
            return Err(format!("cp: {}: Is a directory", dst));
        }

        self.files.insert(dst.to_string(), data);
        Ok(())
    }

    fn move_file(&mut self, src: &str, dst: &str) -> Result<(), String> {
        self.copy_file(src, dst)?;
        self.files.remove(src);
        Ok(())
    }
}

struct TerminalState {
    lines: Vec<String>,
    input: String,
    last_key: u8,
    key_down: bool,
    user: String,
    cwd: String,
    home: String,
    fs: VirtualFs,
    command_history: Vec<String>,
    history_cursor: Option<usize>,
    cursor_pos: usize,
    scrollback_offset: usize,
    available_resolutions: Vec<(usize, usize)>,
    current_resolution: (usize, usize),
    ui_font_scale_percent: usize,
    ui_letter_spacing: i32,
    active_tab: SidebarTab,
    ui_settings_open: bool,
    ui_settings_anim: f32,
    default_editor: String,
    vim: Option<VimSession>,
}

impl TerminalState {
    fn new() -> Self {
        let home = VirtualFs::home_path().to_string();
        let display_settings = load_display_settings();
        let current_resolution = display_settings.current_resolution;
        let mut available_resolutions = default_resolution_modes();
        if !available_resolutions.contains(&current_resolution) {
            available_resolutions.push(current_resolution);
            available_resolutions.sort_unstable();
        }
        Self {
            lines: vec![
                "Welcome to JDOS Console".to_string(),
                "Unix-like shell loaded. Type HELP.".to_string(),
                "Tip: Up/Down for command history. Shift for uppercase.".to_string(),
            ],
            input: String::new(),
            last_key: 0,
            key_down: false,
            user: "jdos".to_string(),
            cwd: home.clone(),
            home,
            fs: VirtualFs::load_or_default(),
            command_history: Vec::new(),
            history_cursor: None,
            cursor_pos: 0,
            scrollback_offset: 0,
            available_resolutions,
            current_resolution,
            ui_font_scale_percent: display_settings.ui_font_scale_percent,
            ui_letter_spacing: display_settings.ui_letter_spacing,
            active_tab: SidebarTab::Term,
            ui_settings_open: false,
            ui_settings_anim: 0.0,
            default_editor: "vim".to_string(),
            vim: None,
        }
    }

    fn prompt_label(&self) -> String {
        format!("{}:{}$", self.user, self.cwd)
    }
}

fn parse_resolution(raw: &str) -> Option<(usize, usize)> {
    let normalized = raw.to_ascii_lowercase();
    let (w, h) = normalized.split_once('x')?;
    let width = w.parse::<usize>().ok()?;
    let height = h.parse::<usize>().ok()?;
    if width < 320 || height < 240 {
        return None;
    }
    Some((width, height))
}

fn resolution_to_string(width: usize, height: usize) -> String {
    format!("{}x{}", width, height)
}

fn default_display_settings() -> DisplaySettings {
    DisplaySettings {
        current_resolution: (DEFAULT_WIDTH, DEFAULT_HEIGHT),
        ui_font_scale_percent: UI_FONT_SCALE_DEFAULT,
        ui_letter_spacing: UI_LETTER_SPACING_DEFAULT,
    }
}

fn sanitize_display_settings(mut settings: DisplaySettings) -> DisplaySettings {
    let (w, h) = settings.current_resolution;
    if w < 320 || h < 240 || !resolution_fits_memory(w, h) {
        settings.current_resolution = (DEFAULT_WIDTH, DEFAULT_HEIGHT);
    }
    settings.ui_font_scale_percent = settings
        .ui_font_scale_percent
        .clamp(UI_FONT_SCALE_MIN, UI_FONT_SCALE_MAX);
    settings.ui_letter_spacing = settings
        .ui_letter_spacing
        .clamp(UI_LETTER_SPACING_MIN, UI_LETTER_SPACING_MAX);
    settings
}

fn load_display_settings() -> DisplaySettings {
    let default = default_display_settings();
    let Ok(raw) = fs::read_to_string(DISPLAY_SETTINGS_FILE) else {
        return default;
    };
    let Ok(settings) = serde_json::from_str::<DisplaySettings>(&raw) else {
        return default;
    };
    sanitize_display_settings(settings)
}

fn display_settings_from_terminal(terminal: &TerminalState) -> DisplaySettings {
    sanitize_display_settings(DisplaySettings {
        current_resolution: terminal.current_resolution,
        ui_font_scale_percent: terminal.ui_font_scale_percent,
        ui_letter_spacing: terminal.ui_letter_spacing,
    })
}

fn persist_display_settings(settings: &DisplaySettings) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(&settings)
        .map_err(|e| format!("persist: serialize display settings failed: {}", e))?;
    fs::write(DISPLAY_SETTINGS_FILE, serialized)
        .map_err(|e| format!("persist: write display settings failed: {}", e))
}

fn default_resolution_modes() -> Vec<(usize, usize)> {
    vec![
        (1280, 720),
        (1440, 900),
        (1600, 900),
        (1680, 1050),
        (1920, 1080),
        (2560, 1440),
        (2560, 1600),
        (2880, 1800),
        (3024, 1964),
        (3456, 2234),
        (5120, 2880),
    ]
}

fn host_window_config(render_width: usize, render_height: usize) -> (usize, usize, usize) {
    let (max_w, max_h) = if render_width >= 3000 || render_height >= 1800 {
        (MAX_HOST_WINDOW_WIDTH_RETINA, MAX_HOST_WINDOW_HEIGHT_RETINA)
    } else {
        (MAX_HOST_WINDOW_WIDTH_STD, MAX_HOST_WINDOW_HEIGHT_STD)
    };

    let mut scale = 1usize;
    while (render_width + scale - 1) / scale > max_w
        || (render_height + scale - 1) / scale > max_h
    {
        scale += 1;
    }

    (
        (render_width + scale - 1) / scale,
        (render_height + scale - 1) / scale,
        scale,
    )
}

fn doom_wad_candidates() -> [&'static str; 8] {
    [
        "doom1.wad",
        "DOOM1.WAD",
        "doom.wad",
        "DOOM.WAD",
        "doom2.wad",
        "DOOM2.WAD",
        "freedoom1.wad",
        "FREEDOOM1.WAD",
    ]
}

fn discover_wad_by_directory_scan(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut fallback: Option<PathBuf> = None;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }

        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };

        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".wad") {
            continue;
        }

        if lower == "doom1.wad"
            || lower == "doom.wad"
            || lower == "doom2.wad"
            || lower == "freedoom1.wad"
        {
            return Some(path);
        }

        if fallback.is_none() {
            fallback = Some(path);
        }
    }

    fallback
}

fn detect_doom_wad_path(doom_dir: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("DOOM_WAD") {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Ok(raw) = std::env::var("DOOM_IWAD") {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Some(path);
        }
    }

    let mut search_dirs = vec![
        doom_dir.to_path_buf(),
        doom_dir.join("assets"),
        doom_dir.join("iwad"),
        PathBuf::from("."),
    ];
    if let Some(parent) = doom_dir.parent() {
        search_dirs.push(parent.to_path_buf());
    }

    for dir in search_dirs {
        for name in doom_wad_candidates() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }

        if let Some(candidate) = discover_wad_by_directory_scan(&dir) {
            return Some(candidate);
        }
    }
    None
}

fn download_shareware_wad(doom_dir: &Path) -> Result<PathBuf, String> {
    let target = doom_dir.join("doom1.wad");
    if target.is_file() {
        return Ok(target);
    }

    let status = Command::new("curl")
        .arg("-L")
        .arg("--fail")
        .arg("--silent")
        .arg("--show-error")
        .arg("--output")
        .arg(&target)
        .arg(DOOM_SHAREWARE_WAD_URL)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("failed to run curl for WAD download: {}", e))?;

    if !status.success() {
        let _ = fs::remove_file(&target);
        return Err("auto-download of shareware WAD failed".to_string());
    }

    let size = fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
    if size < 1024 {
        let _ = fs::remove_file(&target);
        return Err("downloaded WAD looks invalid (too small)".to_string());
    }

    Ok(target)
}

fn doom_launch_resolution() -> (usize, usize) {
    if let Ok(raw) = std::env::var("JDOS_DOOM_RESOLUTION") {
        if let Some((w, h)) = parse_resolution(&raw) {
            return (w, h);
        }
    }
    DOOM_DEFAULT_RESOLUTION
}

#[cfg(target_os = "macos")]
fn focus_process_on_macos(pid: u32) {
    let script = format!(
        "tell application \"System Events\" to set frontmost of (first process whose unix id is {}) to true",
        pid
    );
    let _ = Command::new("osascript")
        .arg("-e")
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(target_os = "macos"))]
fn focus_process_on_macos(_pid: u32) {}

fn launch_real_doom() -> Result<(std::process::Child, String), String> {
    let doom_dir = fs::canonicalize(Path::new(REAL_DOOM_DIR)).map_err(|e| {
        format!(
            "real DOOM engine missing: clone https://github.com/cristicbz/rust-doom into {} ({})",
            REAL_DOOM_DIR, e
        )
    })?;
    if !doom_dir.join("Cargo.toml").is_file() {
        return Err(format!(
            "real DOOM engine missing: clone https://github.com/cristicbz/rust-doom into {}",
            REAL_DOOM_DIR
        ));
    }

    let doom_bin = doom_dir.join("target/release/rs_doom");
    let should_build = cfg!(target_os = "macos") || !doom_bin.is_file();
    if should_build {
        let build_status = Command::new("cargo")
            .current_dir(&doom_dir)
            .arg("build")
            .arg("--release")
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| format!("failed to build rust-doom release binary: {}", e))?;

        if !build_status.success() {
            return Err(format!(
                "failed to build rust-doom release binary (status: {})",
                build_status
            ));
        }
    }

    let mut auto_downloaded = false;
    let wad_path = if let Some(path) = detect_doom_wad_path(&doom_dir) {
        path
    } else {
        auto_downloaded = true;
        match download_shareware_wad(&doom_dir) {
            Ok(path) => path,
            Err(err) => {
                return Err(format!(
                    "WAD not found and auto-download failed ({}). Place doom1.wad or doom2.wad in rust-doom or set DOOM_WAD",
                    err
                ));
            }
        }
    };
    let wad_path = fs::canonicalize(&wad_path)
        .map_err(|e| format!("failed to resolve IWAD path {}: {}", wad_path.display(), e))?;

    let (doom_w, doom_h) = doom_launch_resolution();
    let launch_res = resolution_to_string(doom_w, doom_h);

    let child = Command::new(&doom_bin)
        .current_dir(&doom_dir)
        .arg("--iwad")
        .arg(&wad_path)
        .arg("--resolution")
        .arg(&launch_res)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to start rust-doom binary {}: {}", doom_bin.display(), e))?;

    let child_id = child.id();
    focus_process_on_macos(child_id);

    let wad_label = wad_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("custom.wad");
    if auto_downloaded {
        Ok((child, format!(
            "Downloaded shareware IWAD and launched real DOOM (pid {}) using {} at {}",
            child_id,
            wad_label,
            launch_res
        )))
    } else {
        Ok((child, format!(
            "Launching real DOOM (pid {}) using {} at {}",
            child_id,
            wad_label,
            launch_res
        )))
    }
}

fn resolution_fits_memory(width: usize, height: usize) -> bool {
    let Some(pixels) = width.checked_mul(height) else {
        return false;
    };
    let Some(bytes) = pixels.checked_mul(4) else {
        return false;
    };
    let Some(end) = FB_OFFSET.checked_add(bytes) else {
        return false;
    };
    end < KBD_OFFSET
}

fn push_terminal_line(terminal: &mut TerminalState, line: impl Into<String>) {
    terminal.lines.push(line.into());
    if terminal.lines.len() > MAX_TERMINAL_HISTORY {
        let trim = terminal.lines.len() - MAX_TERMINAL_HISTORY;
        terminal.lines.drain(0..trim);
    }
}

fn persist_fs_or_report(terminal: &mut TerminalState) {
    if let Err(err) = terminal.fs.persist() {
        push_terminal_line(terminal, err);
    }
}

fn persist_display_settings_or_report(terminal: &mut TerminalState) {
    let settings = display_settings_from_terminal(terminal);
    if let Err(err) = persist_display_settings(&settings) {
        push_terminal_line(terminal, err);
    }
}

fn terminal_panel_rect(width: usize, height: usize) -> (usize, usize, usize, usize) {
    let margin_x = (width / 14).clamp(12, 96);
    let margin_y = (height / 12).clamp(10, 72);
    let panel_x = margin_x.min(width.saturating_sub(1));
    let panel_y = margin_y.min(height.saturating_sub(1));
    let panel_w = width.saturating_sub(margin_x * 2).max(200);
    let panel_h = height.saturating_sub(margin_y * 2).max(160);
    (panel_x, panel_y, panel_w, panel_h)
}

#[derive(Clone, Copy)]
struct TerminalLayout {
    panel_x: usize,
    panel_y: usize,
    panel_w: usize,
    panel_h: usize,
    sidebar_w: usize,
    content_x: usize,
    content_w: usize,
    body_x: usize,
    body_y: usize,
    body_w: usize,
    body_h: usize,
    prompt_y: usize,
    prompt_h: usize,
}

fn terminal_layout(width: usize, height: usize, font_scale_percent: usize) -> TerminalLayout {
    let (panel_x, panel_y, panel_w, panel_h) = terminal_panel_rect(width, height);
    let sidebar_w = panel_w.clamp(88, 108);
    let content_x = panel_x + sidebar_w + 10;
    let content_w = panel_w.saturating_sub(sidebar_w + 20);
    let body_x = content_x + 12;
    let body_y = panel_y + 64;

    let prompt_effective_scale = effective_text_pixel_scale(2, width, height, font_scale_percent);
    let prompt_h = (8 * prompt_effective_scale) + 16;
    let prompt_y = panel_y + panel_h.saturating_sub(prompt_h + 14);
    let body_w = content_w.saturating_sub(24);
    let body_h = prompt_y.saturating_sub(body_y + 10);

    TerminalLayout {
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        sidebar_w,
        content_x,
        content_w,
        body_x,
        body_y,
        body_w,
        body_h,
        prompt_y,
        prompt_h,
    }
}

fn terminal_sidebar_tab_rect(layout: &TerminalLayout, index: usize) -> (usize, usize, usize, usize) {
    (
        layout.panel_x + 10,
        layout.panel_y + 78 + (index * 52),
        layout.sidebar_w.saturating_sub(20),
        38,
    )
}

fn terminal_system_button_rect(
    layout: &TerminalLayout,
    width: usize,
    height: usize,
    index: usize,
) -> (usize, usize, usize, usize) {
    let ui_scale = terminal_button_scale(width, height);
    let button_gap = 12 + (ui_scale.saturating_sub(1) * 5);
    let button_h = 34 + (ui_scale.saturating_sub(1) * 14);
    let button_w = (layout
        .body_w
        .saturating_sub(button_gap.saturating_mul(4))
        / 3)
        .max(1);
    let button_x = layout.body_x + button_gap + (index * (button_w + button_gap));
    let button_y = layout
        .body_y
        .saturating_add(layout.body_h.saturating_sub(button_h + button_gap));
    (button_x, button_y, button_w, button_h)
}

fn terminal_files_up_rect(layout: &TerminalLayout, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let ui_scale = terminal_button_scale(width, height);
    let up_w = 84 + (ui_scale.saturating_sub(1) * 24);
    let up_h = 26 + (ui_scale.saturating_sub(1) * 10);
    (layout.body_x + 14, layout.body_y + 44, up_w, up_h)
}

fn terminal_files_row_height(width: usize, height: usize) -> usize {
    FILE_BROWSER_ROW_HEIGHT + (terminal_button_scale(width, height).saturating_sub(1) * 12)
}

fn terminal_files_list_rect(
    layout: &TerminalLayout,
    width: usize,
    height: usize,
) -> (usize, usize, usize, usize) {
    let (_, up_y, _, up_h) = terminal_files_up_rect(layout, width, height);
    let list_x = layout.body_x + 14;
    let list_y = up_y + up_h + 12;
    let list_w = layout.body_w.saturating_sub(28);
    let consumed_h = list_y.saturating_sub(layout.body_y) + 44;
    let list_h = layout.body_h.saturating_sub(consumed_h).max(56);
    (list_x, list_y, list_w, list_h)
}

fn terminal_files_row_rect(
    layout: &TerminalLayout,
    width: usize,
    height: usize,
    row_index: usize,
) -> (usize, usize, usize, usize) {
    let (list_x, list_y, list_w, _list_h) = terminal_files_list_rect(layout, width, height);
    let row_h = terminal_files_row_height(width, height);
    let row_y = list_y + (row_index * row_h);
    (
        list_x,
        row_y,
        list_w,
        row_h.saturating_sub(2),
    )
}

fn terminal_files_max_rows(layout: &TerminalLayout, width: usize, height: usize) -> usize {
    let (_x, _y, _w, list_h) = terminal_files_list_rect(layout, width, height);
    (list_h / terminal_files_row_height(width, height)).max(1)
}

fn terminal_settings_icon_rect(width: usize, height: usize) -> (usize, usize, usize, usize) {
    let ui_scale = terminal_button_scale(width, height);
    let (panel_x, panel_y, _panel_w, panel_h) = terminal_panel_rect(width, height);
    let icon_w = 56 + (ui_scale.saturating_sub(1) * 24);
    let icon_h = 34 + (ui_scale.saturating_sub(1) * 14);
    (
        panel_x + 14,
        panel_y + panel_h.saturating_sub(icon_h + 14),
        icon_w,
        icon_h,
    )
}

fn terminal_settings_overlay_rect(
    width: usize,
    height: usize,
    anim_progress: f32,
) -> (usize, usize, usize, usize) {
    let ui_scale = terminal_button_scale(width, height);
    let (panel_x, panel_y, panel_w, _panel_h) = terminal_panel_rect(width, height);
    let overlay_w = panel_w.min(760);
    let overlay_h = 236 + (ui_scale.saturating_sub(1) * 44);
    let overlay_x = panel_x + (panel_w.saturating_sub(overlay_w)) / 2;
    let slide_offset = ((1.0 - anim_progress.clamp(0.0, 1.0)) * 28.0) as usize;
    let overlay_y = panel_y + 94 + (ui_scale.saturating_sub(1) * 8) + slide_offset;
    (overlay_x, overlay_y, overlay_w, overlay_h)
}

fn terminal_settings_close_rect(
    width: usize,
    height: usize,
    overlay_x: usize,
    overlay_y: usize,
    overlay_w: usize,
) -> (usize, usize, usize, usize) {
    let ui_scale = terminal_button_scale(width, height);
    let close_w = 22 + (ui_scale.saturating_sub(1) * 8);
    let close_h = 18 + (ui_scale.saturating_sub(1) * 6);
    let close_x = overlay_x + overlay_w.saturating_sub(close_w + 10);
    let close_y = overlay_y + 8;
    (close_x, close_y, close_w, close_h)
}

fn point_in_rect(px: usize, py: usize, x: usize, y: usize, w: usize, h: usize) -> bool {
    px >= x && py >= y && px < x + w && py < y + h
}

fn open_vim_session(terminal: &mut TerminalState, raw_path: &str) {
    let path = VirtualFs::normalize_path(&terminal.cwd, raw_path);
    if terminal.fs.is_dir(&path) {
        push_terminal_line(terminal, format!("vim: {}: Is a directory", path));
        return;
    }

    if !terminal.fs.is_file(&path) {
        if let Err(err) = terminal.fs.touch(&path) {
            push_terminal_line(terminal, err);
            return;
        }
        persist_fs_or_report(terminal);
    }

    match terminal.fs.read_file(&path) {
        Ok(contents) => {
            terminal.vim = Some(VimSession {
                file_path: path.clone(),
                buffer: contents,
                dirty: false,
            });
            push_terminal_line(
                terminal,
                format!(
                    "Opened {} in vim. Ctrl+S save, Ctrl+X exit",
                    path
                ),
            );
        }
        Err(err) => push_terminal_line(terminal, err),
    }
}

fn key_to_ascii(key: Key, shift: bool) -> Option<u8> {
    match key {
        Key::A => Some(if shift { b'A' } else { b'a' }),
        Key::B => Some(if shift { b'B' } else { b'b' }),
        Key::C => Some(if shift { b'C' } else { b'c' }),
        Key::D => Some(if shift { b'D' } else { b'd' }),
        Key::E => Some(if shift { b'E' } else { b'e' }),
        Key::F => Some(if shift { b'F' } else { b'f' }),
        Key::G => Some(if shift { b'G' } else { b'g' }),
        Key::H => Some(if shift { b'H' } else { b'h' }),
        Key::I => Some(if shift { b'I' } else { b'i' }),
        Key::J => Some(if shift { b'J' } else { b'j' }),
        Key::K => Some(if shift { b'K' } else { b'k' }),
        Key::L => Some(if shift { b'L' } else { b'l' }),
        Key::M => Some(if shift { b'M' } else { b'm' }),
        Key::N => Some(if shift { b'N' } else { b'n' }),
        Key::O => Some(if shift { b'O' } else { b'o' }),
        Key::P => Some(if shift { b'P' } else { b'p' }),
        Key::Q => Some(if shift { b'Q' } else { b'q' }),
        Key::R => Some(if shift { b'R' } else { b'r' }),
        Key::S => Some(if shift { b'S' } else { b's' }),
        Key::T => Some(if shift { b'T' } else { b't' }),
        Key::U => Some(if shift { b'U' } else { b'u' }),
        Key::V => Some(if shift { b'V' } else { b'v' }),
        Key::W => Some(if shift { b'W' } else { b'w' }),
        Key::X => Some(if shift { b'X' } else { b'x' }),
        Key::Y => Some(if shift { b'Y' } else { b'y' }),
        Key::Z => Some(if shift { b'Z' } else { b'z' }),
        Key::Space => Some(b' '),
        Key::Enter => Some(13),
        Key::Backspace => Some(8),
        Key::Key0 => Some(if shift { b')' } else { b'0' }),
        Key::Key1 => Some(if shift { b'!' } else { b'1' }),
        Key::Key2 => Some(if shift { b'@' } else { b'2' }),
        Key::Key3 => Some(if shift { b'#' } else { b'3' }),
        Key::Key4 => Some(if shift { b'$' } else { b'4' }),
        Key::Key5 => Some(if shift { b'%' } else { b'5' }),
        Key::Key6 => Some(if shift { b'^' } else { b'6' }),
        Key::Key7 => Some(if shift { b'&' } else { b'7' }),
        Key::Key8 => Some(if shift { b'*' } else { b'8' }),
        Key::Key9 => Some(if shift { b'(' } else { b'9' }),
        Key::Slash => Some(if shift { b'?' } else { b'/' }),
        Key::Period => Some(if shift { b'>' } else { b'.' }),
        Key::Minus => Some(if shift { b'_' } else { b'-' }),
        Key::Comma => Some(if shift { b'<' } else { b',' }),
        _ => None,
    }
}

fn key_to_input_char(key: Key, shift: bool) -> Option<char> {
    match key_to_ascii(key, shift) {
        Some(v) if (v as char).is_ascii_graphic() || v == b' ' => Some(v as char),
        _ => None,
    }
}

fn execute_command(
    terminal: &mut TerminalState,
    command: &str,
    cycles: usize,
    jdos_metrics: &JdosMetrics,
) -> ShellAction {
    let line = command.trim();
    if line.is_empty() {
        return ShellAction::None;
    }

    push_terminal_line(terminal, format!("{} {}", terminal.prompt_label(), line));

    let mut parts = line.split_whitespace();
    let Some(cmd_raw) = parts.next() else {
        return ShellAction::None;
    };
    let cmd = cmd_raw.to_ascii_lowercase();
    let args: Vec<&str> = parts.collect();

    match cmd.as_str() {
        "help" | "man" => {
            push_terminal_line(terminal, "Built-ins: HELP MAN INFO STATUS ABOUT VERSION CLEAR");
            push_terminal_line(terminal, "Unix-like: PWD LS CD MKDIR TOUCH CAT WRITE RM CP MV");
            push_terminal_line(terminal, "Identity: WHOAMI UNAME HOME DATE");
            push_terminal_line(terminal, "Display: RESOLUTION <set/add/remove/list/reset> <WxH>");
            push_terminal_line(terminal, "UI: click TERM/SYSTEM/FILES sidebar tabs to switch views");
            push_terminal_line(terminal, "UI: click bottom-left CFG icon for font settings");
            push_terminal_line(terminal, "FILES tab: click a folder to enter it, click a file to prepare CAT");
            push_terminal_line(terminal, "Power: SHUTDOWN RESTART");
            push_terminal_line(terminal, "Game: DOOM run (third-party rust-doom)");
            push_terminal_line(terminal, "Editor: EDIT <file> (default vim), VIM <file>");
            push_terminal_line(terminal, "Data in /home/jdos is persisted between runs");
        }
        "info" => {
            push_terminal_line(
                terminal,
                format!(
                    "Memory: 64MB | Framebuffer: {} ARGB8888",
                    resolution_to_string(
                        terminal.current_resolution.0,
                        terminal.current_resolution.1
                    )
                ),
            );
            push_terminal_line(terminal, "Home partition mounted at /home/jdos");
            push_terminal_line(
                terminal,
                format!("Home storage file: {}", VirtualFs::STATE_FILE),
            );
            push_terminal_line(
                terminal,
                format!("Default editor: {}", terminal.default_editor),
            );
            push_terminal_line(terminal, &format!("MMIO: KBD {:#X} | SYS {:#X}", KBD_OFFSET, SYS_INFO_OFFSET));
        }
        "status" => {
            push_terminal_line(
                terminal,
                format!(
                    "CPU: {:02}% | Active Cores: {}/{} | Cycles: {}",
                    jdos_metrics.cpu_percent,
                    jdos_metrics.cpu_active_cores,
                    jdos_metrics.cpu_total_cores,
                    cycles
                ),
            );
            push_terminal_line(
                terminal,
                format!(
                    "RAM: {:.1}/{:.1} GiB ({}%)",
                    bytes_to_gib(jdos_metrics.ram_used_bytes),
                    bytes_to_gib(jdos_metrics.ram_total_bytes),
                    jdos_metrics.ram_percent()
                ),
            );
        }
        "about" => {
            push_terminal_line(terminal, "JDOS VM - custom ISA monitor and Unix-like shell");
        }
        "version" => {
            push_terminal_line(terminal, "JDOS Console v0.2.0");
        }
        "clear" => {
            terminal.lines.clear();
            terminal.scrollback_offset = 0;
        }
        "settings" => {
            push_terminal_line(
                terminal,
                "settings command deprecated: click bottom-left CFG icon",
            );
        }
        "shutdown" => {
            push_terminal_line(terminal, "System is shutting down...");
            return ShellAction::Shutdown;
        }
        "restart" => {
            push_terminal_line(terminal, "System restarting...");
            return ShellAction::Restart;
        }
        "pwd" => {
            push_terminal_line(terminal, terminal.cwd.clone());
        }
        "home" => {
            push_terminal_line(terminal, terminal.home.clone());
        }
        "whoami" => {
            push_terminal_line(terminal, terminal.user.clone());
        }
        "uname" => {
            push_terminal_line(terminal, "JDOS Darwin-like 0.2.0");
        }
        "date" => {
            match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                Ok(v) => push_terminal_line(terminal, format!("unix-seconds {}", v.as_secs())),
                Err(_) => push_terminal_line(terminal, "date unavailable"),
            }
        }
        "ls" => {
            let target = args.first().copied().unwrap_or(".");
            let path = VirtualFs::normalize_path(&terminal.cwd, target);
            match terminal.fs.list_dir(&path) {
                Ok(items) if items.is_empty() => push_terminal_line(terminal, "(empty)"),
                Ok(items) => push_terminal_line(terminal, items.join("  ")),
                Err(err) => push_terminal_line(terminal, err),
            }
        }
        "cd" => {
            let target = args.first().copied().unwrap_or(&terminal.home);
            let path = VirtualFs::normalize_path(&terminal.cwd, target);
            if terminal.fs.is_dir(&path) {
                terminal.cwd = path;
            } else {
                push_terminal_line(terminal, format!("cd: {}: No such directory", path));
            }
        }
        "mkdir" => {
            if args.is_empty() {
                push_terminal_line(terminal, "usage: mkdir <dir> [...]");
            }
            let mut changed = false;
            for arg in args {
                let path = VirtualFs::normalize_path(&terminal.cwd, arg);
                if let Err(err) = terminal.fs.mkdir(&path) {
                    push_terminal_line(terminal, err);
                } else {
                    changed = true;
                }
            }
            if changed {
                persist_fs_or_report(terminal);
            }
        }
        "touch" => {
            if args.is_empty() {
                push_terminal_line(terminal, "usage: touch <file> [...]");
            }
            let mut changed = false;
            for arg in args {
                let path = VirtualFs::normalize_path(&terminal.cwd, arg);
                if let Err(err) = terminal.fs.touch(&path) {
                    push_terminal_line(terminal, err);
                } else {
                    changed = true;
                }
            }
            if changed {
                persist_fs_or_report(terminal);
            }
        }
        "cat" => {
            if args.len() != 1 {
                push_terminal_line(terminal, "usage: cat <file>");
            } else {
                let path = VirtualFs::normalize_path(&terminal.cwd, args[0]);
                match terminal.fs.read_file(&path) {
                    Ok(contents) => {
                        for line in contents.lines() {
                            push_terminal_line(terminal, line.to_string());
                        }
                    }
                    Err(err) => push_terminal_line(terminal, err),
                }
            }
        }
        "write" => {
            if args.len() < 2 {
                push_terminal_line(terminal, "usage: write <file> <text>");
            } else {
                let path = VirtualFs::normalize_path(&terminal.cwd, args[0]);
                let contents = args[1..].join(" ");
                if let Err(err) = terminal.fs.write_file(&path, &contents) {
                    push_terminal_line(terminal, err);
                } else {
                    persist_fs_or_report(terminal);
                }
            }
        }
        "rm" => {
            if args.len() != 1 {
                push_terminal_line(terminal, "usage: rm <path>");
            } else {
                let path = VirtualFs::normalize_path(&terminal.cwd, args[0]);
                if let Err(err) = terminal.fs.remove(&path) {
                    push_terminal_line(terminal, err);
                } else {
                    persist_fs_or_report(terminal);
                }
            }
        }
        "cp" => {
            if args.len() != 2 {
                push_terminal_line(terminal, "usage: cp <src_file> <dst_file>");
            } else {
                let src = VirtualFs::normalize_path(&terminal.cwd, args[0]);
                let dst = VirtualFs::normalize_path(&terminal.cwd, args[1]);
                if let Err(err) = terminal.fs.copy_file(&src, &dst) {
                    push_terminal_line(terminal, err);
                } else {
                    persist_fs_or_report(terminal);
                }
            }
        }
        "mv" => {
            if args.len() != 2 {
                push_terminal_line(terminal, "usage: mv <src_file> <dst_file>");
            } else {
                let src = VirtualFs::normalize_path(&terminal.cwd, args[0]);
                let dst = VirtualFs::normalize_path(&terminal.cwd, args[1]);
                if let Err(err) = terminal.fs.move_file(&src, &dst) {
                    push_terminal_line(terminal, err);
                } else {
                    persist_fs_or_report(terminal);
                }
            }
        }
        "edit" => {
            if args.len() != 1 {
                push_terminal_line(terminal, "usage: edit <file>");
            } else if terminal.default_editor == "vim" {
                open_vim_session(terminal, args[0]);
            } else {
                push_terminal_line(
                    terminal,
                    format!("edit: unsupported default editor {}", terminal.default_editor),
                );
            }
        }
        "vim" => {
            if args.len() != 1 {
                push_terminal_line(terminal, "usage: vim <file>");
            } else {
                open_vim_session(terminal, args[0]);
            }
        }
        "resolution" => {
            let Some(action_raw) = args.first().copied() else {
                push_terminal_line(
                    terminal,
                    "usage: resolution <set/add/remove/list/reset> <resolution>",
                );
                return ShellAction::None;
            };

            match action_raw.to_ascii_lowercase().as_str() {
                "list" => {
                    if terminal.available_resolutions.is_empty() {
                        push_terminal_line(terminal, "No resolutions available.");
                    } else {
                        let mut rendered = Vec::new();
                        for (w, h) in &terminal.available_resolutions {
                            let mark = if (*w, *h) == terminal.current_resolution {
                                "*"
                            } else {
                                " "
                            };
                            rendered.push(format!("{} {}", mark, resolution_to_string(*w, *h)));
                        }
                        push_terminal_line(terminal, rendered.join(" | "));
                    }
                }
                "add" => {
                    if args.len() < 2 {
                        push_terminal_line(terminal, "usage: resolution add <WxH>");
                    } else if let Some((w, h)) = parse_resolution(args[1]) {
                        if !resolution_fits_memory(w, h) {
                            push_terminal_line(terminal, "resolution add: exceeds framebuffer memory limit");
                        } else if terminal.available_resolutions.contains(&(w, h)) {
                            push_terminal_line(terminal, "resolution add: already exists");
                        } else {
                            terminal.available_resolutions.push((w, h));
                            terminal.available_resolutions.sort_unstable();
                            push_terminal_line(
                                terminal,
                                format!("resolution added {}", resolution_to_string(w, h)),
                            );
                        }
                    } else {
                        push_terminal_line(terminal, "resolution add: invalid format, use WxH");
                    }
                }
                "remove" => {
                    if args.len() < 2 {
                        push_terminal_line(terminal, "usage: resolution remove <WxH>");
                    } else if let Some((w, h)) = parse_resolution(args[1]) {
                        if (w, h) == terminal.current_resolution {
                            push_terminal_line(
                                terminal,
                                "resolution remove: cannot remove current resolution",
                            );
                        } else if let Some(idx) = terminal
                            .available_resolutions
                            .iter()
                            .position(|r| *r == (w, h))
                        {
                            terminal.available_resolutions.remove(idx);
                            push_terminal_line(
                                terminal,
                                format!("resolution removed {}", resolution_to_string(w, h)),
                            );
                        } else {
                            push_terminal_line(terminal, "resolution remove: resolution not found");
                        }
                    } else {
                        push_terminal_line(terminal, "resolution remove: invalid format, use WxH");
                    }
                }
                "set" => {
                    if args.len() < 2 {
                        push_terminal_line(terminal, "usage: resolution set <WxH>");
                    } else if let Some((w, h)) = parse_resolution(args[1]) {
                        if !resolution_fits_memory(w, h) {
                            push_terminal_line(terminal, "resolution set: exceeds framebuffer memory limit");
                        } else if !terminal.available_resolutions.contains(&(w, h)) {
                            push_terminal_line(
                                terminal,
                                "resolution set: not in list (use resolution add first)",
                            );
                        } else if terminal.current_resolution == (w, h) {
                            push_terminal_line(terminal, "resolution set: already active");
                        } else {
                            terminal.current_resolution = (w, h);
                            persist_display_settings_or_report(terminal);
                            push_terminal_line(
                                terminal,
                                format!("switching resolution to {}", resolution_to_string(w, h)),
                            );
                            return ShellAction::SetResolution(w, h);
                        }
                    } else {
                        push_terminal_line(terminal, "resolution set: invalid format, use WxH");
                    }
                }
                "reset" => {
                    if args.len() > 1 {
                        push_terminal_line(terminal, "usage: resolution reset");
                    } else {
                        let mut defaults = default_resolution_modes();
                        if !defaults.contains(&terminal.current_resolution) {
                            defaults.push(terminal.current_resolution);
                            defaults.sort_unstable();
                        }
                        terminal.available_resolutions = defaults;
                        push_terminal_line(
                            terminal,
                            format!(
                                "resolution reset complete (current {} kept)",
                                resolution_to_string(
                                    terminal.current_resolution.0,
                                    terminal.current_resolution.1
                                )
                            ),
                        );
                    }
                }
                _ => {
                    push_terminal_line(
                        terminal,
                        "usage: resolution <set/add/remove/list/reset> <resolution>",
                    );
                }
            }
        }
        "doom" => {
            if !args.is_empty() {
                let action = args[0].to_ascii_lowercase();
                if action == "run"
                    || (action == "external"
                    && args.get(1).map(|v| v.to_ascii_lowercase()) == Some("run".to_string())
                    )
                {
                    match launch_real_doom() {
                        Ok((child, msg)) => {
                            push_terminal_line(terminal, msg);
                            push_terminal_line(
                                terminal,
                                "Launching third-party rust-doom in a separate window...",
                            );
                            push_terminal_line(
                                terminal,
                                "If it appears hidden, use Cmd+Tab and select Rusty Doom.",
                            );
                            return ShellAction::RunAndSuspend(child);
                        }
                        Err(err) => push_terminal_line(terminal, format!("DOOM run error: {}", err)),
                    }
                } else {
                    push_terminal_line(terminal, "usage: DOOM run");
                }
            } else {
                push_terminal_line(terminal, "usage: DOOM run");
            }
        }
        _ => {
            push_terminal_line(terminal, format!("{}: command not found", cmd_raw));
            push_terminal_line(terminal, "Use HELP to list supported commands.");
        }
    }

    ShellAction::None
}

fn apply_shell_action(
    action: ShellAction,
    pending_resolution: &mut Option<(usize, usize)>,
    pending_shutdown: &mut bool,
    pending_restart: &mut bool,
    pending_suspend: &mut Option<std::process::Child>,
) {
    match action {
        ShellAction::SetResolution(w, h) => {
            *pending_resolution = Some((w, h));
        }
        ShellAction::Shutdown => {
            *pending_shutdown = true;
        }
        ShellAction::Restart => {
            *pending_restart = true;
        }
        ShellAction::RunAndSuspend(child) => {
            *pending_suspend = Some(child);
        }
        ShellAction::None => {}
    }
}

fn fill_framebuffer(memory: &mut [u8], width: usize, height: usize, argb: u32) {
    let fb_size_bytes = width * height * 4;
    let fb_start = FB_OFFSET;
    let fb_end = fb_start + fb_size_bytes;
    
    if fb_end > memory.len() { return; }
    
    let fb = &mut memory[fb_start..fb_end];
    let a = ((argb >> 24) & 0xFF) as u8;
    let r = ((argb >> 16) & 0xFF) as u8;
    let g = ((argb >> 8) & 0xFF) as u8;
    let b = (argb & 0xFF) as u8;
    
    for chunk in fb.chunks_exact_mut(4) {
        chunk[0] = a;
        chunk[1] = r;
        chunk[2] = g;
        chunk[3] = b;
    }
}

fn draw_rect(
    memory: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    argb: u32,
) {
    let x_end = x.saturating_add(w).min(width);
    let y_end = y.saturating_add(h).min(height);
    
    if x_end <= x || y_end <= y { return; }
    
    let a = ((argb >> 24) & 0xFF) as u8;
    let r = ((argb >> 16) & 0xFF) as u8;
    let g = ((argb >> 8) & 0xFF) as u8;
    let b = (argb & 0xFF) as u8;
    
    for yy in y..y_end {
        let row_start = FB_OFFSET + (yy * width + x) * 4;
        let row_end = FB_OFFSET + (yy * width + x_end) * 4;
        if row_end > memory.len() { break; }
        
        let row = &mut memory[row_start..row_end];
        for chunk in row.chunks_exact_mut(4) {
            chunk[0] = a;
            chunk[1] = r;
            chunk[2] = g;
            chunk[3] = b;
        }
    }
}

fn set_pixel_argb(
    memory: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    argb: u32,
) {
    if x >= width || y >= height {
        return;
    }
    let idx = FB_OFFSET + ((y * width + x) * 4);
    if idx + 3 >= memory.len() {
        return;
    }

    memory[idx] = ((argb >> 24) & 0xFF) as u8;
    memory[idx + 1] = ((argb >> 16) & 0xFF) as u8;
    memory[idx + 2] = ((argb >> 8) & 0xFF) as u8;
    memory[idx + 3] = (argb & 0xFF) as u8;
}

fn draw_rounded_rect(
    memory: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    radius: usize,
    argb: u32,
) {
    let x_end = x.saturating_add(w).min(width);
    let y_end = y.saturating_add(h).min(height);
    if x_end <= x || y_end <= y {
        return;
    }

    let draw_w = x_end - x;
    let draw_h = y_end - y;
    let radius = radius.min(draw_w / 2).min(draw_h / 2);
    if radius == 0 {
        draw_rect(memory, width, height, x, y, draw_w, draw_h, argb);
        return;
    }

    let mid_w = draw_w.saturating_sub(radius * 2);
    if mid_w > 0 {
        draw_rect(memory, width, height, x + radius, y, mid_w, draw_h, argb);
    }

    let mid_h = draw_h.saturating_sub(radius * 2);
    if mid_h > 0 {
        draw_rect(memory, width, height, x, y + radius, draw_w, mid_h, argb);
    }

    let rr = (radius as i32) * (radius as i32);
    for yy in 0..radius {
        for xx in 0..radius {
            let dx = radius as i32 - 1 - xx as i32;
            let dy = radius as i32 - 1 - yy as i32;
            if dx * dx + dy * dy <= rr {
                set_pixel_argb(memory, width, height, x + xx, y + yy, argb);
                set_pixel_argb(memory, width, height, x + draw_w - radius + xx, y + yy, argb);
                set_pixel_argb(memory, width, height, x + xx, y + draw_h - radius + yy, argb);
                set_pixel_argb(
                    memory,
                    width,
                    height,
                    x + draw_w - radius + xx,
                    y + draw_h - radius + yy,
                    argb,
                );
            }
        }
    }
}

fn adjust_argb_rgb(argb: u32, delta: i16) -> u32 {
    let a = (argb >> 24) & 0xFF;
    let r = ((argb >> 16) & 0xFF) as i16;
    let g = ((argb >> 8) & 0xFF) as i16;
    let b = (argb & 0xFF) as i16;

    let nr = (r + delta).clamp(0, 255) as u32;
    let ng = (g + delta).clamp(0, 255) as u32;
    let nb = (b + delta).clamp(0, 255) as u32;
    (a << 24) | (nr << 16) | (ng << 8) | nb
}

fn draw_apple_button(
    memory: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    base_argb: u32,
    border_argb: u32,
) {
    if w == 0 || h == 0 {
        return;
    }

    let radius = (h / 2).clamp(6, 16);
    draw_rounded_rect(memory, width, height, x, y, w, h, radius, border_argb);
    if w <= 2 || h <= 2 {
        return;
    }

    draw_rounded_rect(
        memory,
        width,
        height,
        x + 1,
        y + 1,
        w.saturating_sub(2),
        h.saturating_sub(2),
        radius.saturating_sub(1),
        base_argb,
    );

    let gloss_h = (h.saturating_sub(2) / 2).max(4);
    if gloss_h > 2 {
        draw_rounded_rect(
            memory,
            width,
            height,
            x + 1,
            y + 1,
            w.saturating_sub(2),
            gloss_h,
            radius.saturating_sub(1),
            adjust_argb_rgb(base_argb, 18),
        );
    }
}

fn wrap_line(line: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let chars: Vec<char> = line.chars().collect();
    if chars.len() <= max_chars {
        return vec![line.to_string()];
    }

    let mut out = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + max_chars).min(chars.len());
        out.push(chars[start..end].iter().collect());
        start = end;
    }
    out
}

fn ui_text_scale_factor(width: usize, height: usize) -> usize {
    let (_, _, scale) = host_window_config(width, height);
    scale.max(1)
}

fn terminal_button_scale(width: usize, height: usize) -> usize {
    ui_text_scale_factor(width, height).clamp(1, 3)
}

fn button_label_scale(width: usize, height: usize) -> usize {
    if terminal_button_scale(width, height) > 1 {
        2
    } else {
        1
    }
}

fn text_pixel_height(scale: usize, width: usize, height: usize, font_scale_percent: usize) -> usize {
    8 * effective_text_pixel_scale(scale, width, height, font_scale_percent)
}

fn effective_text_pixel_scale(
    scale: usize,
    width: usize,
    height: usize,
    font_scale_percent: usize,
) -> usize {
    let base = scale.saturating_mul(ui_text_scale_factor(width, height)).max(1) as f32;
    let multiplier = (font_scale_percent as f32 / 100.0).clamp(0.5, 3.0);
    (base * multiplier).round().max(1.0) as usize
}

fn text_char_step_with_style(
    scale: usize,
    width: usize,
    height: usize,
    font_scale_percent: usize,
    letter_spacing: i32,
) -> usize {
    let effective_scale = effective_text_pixel_scale(scale, width, height, font_scale_percent);
    let base_step = if let Some(font) = jetbrains_mono_font() {
        let rt_scale = Scale::uniform((8 * effective_scale).max(8) as f32);
        font.glyph('M').scaled(rt_scale).h_metrics().advance_width
    } else {
        ((8 * effective_scale) + effective_scale) as f32
    };

    (base_step + letter_spacing as f32).max(1.0).round() as usize
}

fn text_width_with_style(
    text: &str,
    scale: usize,
    width: usize,
    height: usize,
    font_scale_percent: usize,
    letter_spacing: i32,
) -> usize {
    let chars = text.chars().count();
    if chars == 0 {
        return 0;
    }
    let step = text_char_step_with_style(
        scale,
        width,
        height,
        font_scale_percent,
        letter_spacing,
    );
    let effective_scale = effective_text_pixel_scale(scale, width, height, font_scale_percent);
    chars * step - effective_scale
}

fn text_width(text: &str, scale: usize, width: usize, height: usize) -> usize {
    text_width_with_style(
        text,
        scale,
        width,
        height,
        UI_FONT_SCALE_DEFAULT,
        UI_LETTER_SPACING_DEFAULT,
    )
}

fn jetbrains_mono_font() -> Option<&'static Font<'static>> {
    static FONT_CACHE: OnceLock<Option<Font<'static>>> = OnceLock::new();
    FONT_CACHE
        .get_or_init(|| {
            for path in JETBRAINS_FONT_PATHS {
                if let Ok(bytes) = fs::read(path) {
                    if let Some(font) = Font::try_from_vec(bytes) {
                        return Some(font);
                    }
                }
            }
            None
        })
        .as_ref()
}

fn blend_pixel_argb(
    memory: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    argb: u32,
    alpha: u8,
) {
    if x >= width || y >= height || alpha == 0 {
        return;
    }
    let idx = FB_OFFSET + ((y * width + x) * 4);
    if idx + 3 >= memory.len() {
        return;
    }

    let src_a = ((argb >> 24) & 0xFF) as u8;
    let src_r = ((argb >> 16) & 0xFF) as u8;
    let src_g = ((argb >> 8) & 0xFF) as u8;
    let src_b = (argb & 0xFF) as u8;

    let eff_a = ((alpha as u16 * src_a as u16) / 255) as u8;
    let inv = 255u16.saturating_sub(eff_a as u16);

    let dst_a = memory[idx];
    let dst_r = memory[idx + 1];
    let dst_g = memory[idx + 2];
    let dst_b = memory[idx + 3];

    memory[idx] = (((eff_a as u16) + (dst_a as u16 * inv) / 255).min(255)) as u8;
    memory[idx + 1] = (((src_r as u16 * eff_a as u16) + (dst_r as u16 * inv)) / 255) as u8;
    memory[idx + 2] = (((src_g as u16 * eff_a as u16) + (dst_g as u16 * inv)) / 255) as u8;
    memory[idx + 3] = (((src_b as u16 * eff_a as u16) + (dst_b as u16 * inv)) / 255) as u8;
}

fn draw_text_styled(
    memory: &mut [u8],
    width: usize,
    height: usize,
    text: &str,
    x: usize,
    y: usize,
    scale: usize,
    argb: u32,
    font_scale_percent: usize,
    letter_spacing: i32,
) {
    if x >= width || y >= height { return; }
    let effective_scale =
        effective_text_pixel_scale(scale, width, height, font_scale_percent);
    let advance = text_char_step_with_style(
        scale,
        width,
        height,
        font_scale_percent,
        letter_spacing,
    ) as f32;

    if let Some(font) = jetbrains_mono_font() {
        let font_px = (8 * effective_scale).max(8) as f32;
        let rt_scale = Scale::uniform(font_px);
        let metrics = font.v_metrics(rt_scale);
        let baseline = y as f32 + metrics.ascent;
        let mut pen_x = x as f32;

        for ch in text.chars() {
            if pen_x >= width as f32 {
                break;
            }

            if ch != ' ' {
                let glyph = font
                    .glyph(ch)
                    .scaled(rt_scale)
                    .positioned(point(pen_x, baseline));
                if let Some(bounds) = glyph.pixel_bounding_box() {
                    glyph.draw(|gx, gy, coverage| {
                        if coverage <= 0.0 {
                            return;
                        }
                        let px_i = bounds.min.x + gx as i32;
                        let py_i = bounds.min.y + gy as i32;
                        if px_i < 0 || py_i < 0 {
                            return;
                        }
                        let px = px_i as usize;
                        let py = py_i as usize;
                        if px >= width || py >= height {
                            return;
                        }
                        blend_pixel_argb(memory, width, height, px, py, argb, (coverage * 255.0) as u8);
                    });
                }
            }

            pen_x += advance;
        }
        return;
    }

    let a = ((argb >> 24) & 0xFF) as u8;
    let r = ((argb >> 16) & 0xFF) as u8;
    let g = ((argb >> 8) & 0xFF) as u8;
    let b = (argb & 0xFF) as u8;

    let mut pen_x = x as f32;
    for ch in text.chars() {
        if pen_x >= width as f32 { break; }
        if let Some(glyph) = BASIC_FONTS.get(ch) {
            for (row, bits) in glyph.iter().enumerate() {
                if *bits == 0 { continue; }
                let py = y + (row * effective_scale);
                if py >= height { break; }

                for col in 0..8 {
                    if (bits & (1 << col)) == 0 {
                        continue;
                    }
                    let px = pen_x as usize + (col * effective_scale);
                    if px >= width { continue; }

                    for dy in 0..effective_scale {
                        if py + dy >= height { break; }
                        let row_addr = FB_OFFSET + ((py + dy) * width) * 4;
                        for dx in 0..effective_scale {
                            if px + dx >= width { break; }
                            let mem_idx = row_addr + (px + dx) * 4;
                            if mem_idx + 3 < memory.len() {
                                memory[mem_idx] = a;
                                memory[mem_idx + 1] = r;
                                memory[mem_idx + 2] = g;
                                memory[mem_idx + 3] = b;
                            }
                        }
                    }
                }
            }
        }
        pen_x += advance;
    }
}

fn draw_text(
    memory: &mut [u8],
    width: usize,
    height: usize,
    text: &str,
    x: usize,
    y: usize,
    scale: usize,
    argb: u32,
) {
    draw_text_styled(
        memory,
        width,
        height,
        text,
        x,
        y,
        scale,
        argb,
        UI_FONT_SCALE_DEFAULT,
        UI_LETTER_SPACING_DEFAULT,
    );
}

fn draw_splash_screen(memory: &mut [u8], width: usize, height: usize, progress: f32) {
    let bg = 0xFF18_18_1A;
    let title = 0xFFF5_F5_F7;
    let bar_bg = 0xFF35_35_37;
    let bar_fg = 0xFF0A_84_FF;

    fill_framebuffer(memory, width, height, bg);

    let clamped = progress.clamp(0.0, 1.0);

    let title_text = "JDOS";
    let title_scale = 14;
    let title_x = (width.saturating_sub(text_width(title_text, title_scale, width, height))) / 2;
    draw_text(memory, width, height, title_text, title_x, 180, title_scale, title);

    let bar_w = 420;
    let bar_h = 6;
    let bar_x = (width.saturating_sub(bar_w)) / 2;
    let bar_y = 430;
    draw_rect(memory, width, height, bar_x, bar_y, bar_w, bar_h, bar_bg);

    let fill_w = ((bar_w as f32) * clamped) as usize;
    draw_rect(
        memory,
        width,
        height,
        bar_x,
        bar_y,
        fill_w,
        bar_h,
        bar_fg,
    );
}

fn draw_terminal_screen(
    memory: &mut [u8],
    width: usize,
    height: usize,
    cycles: usize,
    header_load_progress: u8,
    jdos_metrics: &JdosMetrics,
    terminal: &TerminalState,
) {
    let bg = 0xFF08_0F_14;
    let bg_top = 0xFF0D_15_1C;
    let bg_bottom = 0xFF06_0A_0F;
    let panel_shadow = 0xFF03_06_09;
    let panel = 0xFF12_18_20;
    let panel_border = 0xFF1D_28_35;
    let sidebar = 0xFF0F_14_1B;
    let titlebar = 0xFF16_20_2C;
    let accent = 0xFF1E_BA_D6;
    let accent_soft = 0xFF15_6A_7A;
    let text = 0xFFE2_E8_EF;
    let dim = 0xFF90_9F_B1;
    let font_scale_percent = terminal.ui_font_scale_percent;
    let letter_spacing = terminal.ui_letter_spacing;
    let overlay_anim = terminal.ui_settings_anim.clamp(0.0, 1.0);
    let pulse_phase = cycles % 120;
    let pulse = if pulse_phase < 60 {
        pulse_phase
    } else {
        120 - pulse_phase
    };

    let layout = terminal_layout(width, height, font_scale_percent);
    let panel_x = layout.panel_x;
    let panel_y = layout.panel_y;
    let panel_w = layout.panel_w;
    let panel_h = layout.panel_h;
    let sidebar_w = layout.sidebar_w;
    let content_x = layout.content_x;
    let content_w = layout.content_w;

    fill_framebuffer(memory, width, height, bg);
    draw_rect(memory, width, height, 0, 0, width, height / 2, bg_top);
    draw_rect(memory, width, height, 0, height / 2, width, height / 2, bg_bottom);
    draw_rect(memory, width, height, width / 7, 0, 2, height, 0xFF0D_13_19);
    draw_rect(memory, width, height, width / 2, 0, 2, height, 0xFF0D_13_19);

    draw_rect(memory, width, height, panel_x + 5, panel_y + 5, panel_w, panel_h, panel_shadow);
    draw_rect(memory, width, height, panel_x, panel_y, panel_w, panel_h, panel);
    draw_rect(memory, width, height, panel_x, panel_y, panel_w, 1, panel_border);
    draw_rect(memory, width, height, panel_x, panel_y, 1, panel_h, panel_border);
    draw_rect(memory, width, height, panel_x + panel_w.saturating_sub(1), panel_y, 1, panel_h, panel_border);
    draw_rect(memory, width, height, panel_x, panel_y + panel_h.saturating_sub(1), panel_w, 1, panel_border);

    draw_rect(memory, width, height, panel_x, panel_y, sidebar_w, panel_h, sidebar);
    draw_rect(memory, width, height, content_x, panel_y, content_w, 52, titlebar);

    draw_rect(memory, width, height, panel_x + 18, panel_y + 14, 12, 12, 0xFFFF_5F_57);
    draw_rect(memory, width, height, panel_x + 38, panel_y + 14, 12, 12, 0xFFFEB_C2E);
    draw_rect(memory, width, height, panel_x + 58, panel_y + 14, 12, 12, 0xFF28_C840);

    draw_text_styled(
        memory,
        width,
        height,
        "JDOS",
        panel_x + 16,
        panel_y + 44,
        2,
        dim,
        font_scale_percent,
        letter_spacing,
    );

    for (index, tab) in SidebarTab::all().iter().enumerate() {
        let (tab_x, tab_y, tab_w, tab_h) = terminal_sidebar_tab_rect(&layout, index);
        let is_active = *tab == terminal.active_tab;
        let tab_bg = if is_active { 0xFF19_2B_38 } else { 0xFF12_1A_24 };
        let tab_text = if is_active { text } else { dim };
        draw_apple_button(
            memory,
            width,
            height,
            tab_x,
            tab_y,
            tab_w,
            tab_h,
            tab_bg,
            adjust_argb_rgb(tab_bg, -18),
        );
        if is_active {
            let indicator_h = 12 + (pulse / 7);
            draw_rect(
                memory,
                width,
                height,
                tab_x,
                tab_y + 13,
                4,
                indicator_h,
                accent,
            );
        }
        draw_text_styled(
            memory,
            width,
            height,
            tab.label(),
            tab_x + 12,
            tab_y + (tab_h.saturating_sub(16)) / 2,
            2,
            tab_text,
            font_scale_percent,
            letter_spacing,
        );
    }

    let (icon_x, icon_y, icon_w, icon_h) = terminal_settings_icon_rect(width, height);
    let icon_bg = if terminal.ui_settings_open || overlay_anim > 0.20 {
        accent_soft
    } else {
        0xFF1A_22_2D
    };
    draw_apple_button(
        memory,
        width,
        height,
        icon_x,
        icon_y,
        icon_w,
        icon_h,
        icon_bg,
        adjust_argb_rgb(icon_bg, -16),
    );
    let dot_size = (icon_h / 5).clamp(5, 9);
    let dot_y = icon_y + (icon_h.saturating_sub(dot_size)) / 2;
    let dot_start_x = icon_x + 10;
    let dot_step = dot_size + 4;
    draw_rounded_rect(memory, width, height, dot_start_x, dot_y, dot_size, dot_size, dot_size / 2, accent);
    draw_rounded_rect(memory, width, height, dot_start_x + dot_step, dot_y, dot_size, dot_size, dot_size / 2, accent);
    draw_rounded_rect(memory, width, height, dot_start_x + (dot_step * 2), dot_y, dot_size, dot_size, dot_size / 2, accent);
    let button_text_scale = button_label_scale(width, height);
    let cfg_w = text_width_with_style(
        "CFG",
        button_text_scale,
        width,
        height,
        font_scale_percent,
        letter_spacing,
    );
    let cfg_h = text_pixel_height(button_text_scale, width, height, font_scale_percent);
    draw_text_styled(
        memory,
        width,
        height,
        "CFG",
        icon_x + icon_w.saturating_sub(cfg_w + 8),
        icon_y + (icon_h.saturating_sub(cfg_h)) / 2,
        button_text_scale,
        text,
        font_scale_percent,
        letter_spacing,
    );

    draw_text_styled(
        memory,
        width,
        height,
        terminal.active_tab.title(),
        content_x + 14,
        panel_y + 16,
        2,
        text,
        font_scale_percent,
        letter_spacing,
    );
    if header_load_progress < 100 {
        let load_text = format!("Load {:02}%", header_load_progress);
        let load_w = text_width_with_style(
            &load_text,
            2,
            width,
            height,
            font_scale_percent,
            letter_spacing,
        );
        draw_text_styled(
            memory,
            width,
            height,
            &load_text,
            content_x + content_w.saturating_sub(load_w + 16),
            panel_y + 16,
            2,
            dim,
            font_scale_percent,
            letter_spacing,
        );
    }

    let key_text = if terminal.key_down {
        if terminal.last_key == b' ' {
            "SPACE".to_string()
        } else if terminal.last_key == 13 {
            "ENTER".to_string()
        } else if terminal.last_key == 8 {
            "BACKSPACE".to_string()
        } else if terminal.last_key.is_ascii_graphic() {
            (terminal.last_key as char).to_ascii_uppercase().to_string()
        } else {
            "NONE".to_string()
        }
    } else {
        "NONE".to_string()
    };

    let body_x = layout.body_x;
    let body_y = layout.body_y;
    let body_w = layout.body_w;
    let prompt_scale = 2;
    let prompt_effective_scale =
        effective_text_pixel_scale(prompt_scale, width, height, font_scale_percent);
    let prompt_h = layout.prompt_h;
    let prompt_y = layout.prompt_y;
    let body_h = layout.body_h;

    draw_rect(memory, width, height, body_x, body_y, body_w, body_h, 0xFF0E_14_1D);
    draw_rect(memory, width, height, body_x, body_y, body_w, 1, panel_border);

    let key_chip_w = 104;
    let key_chip_x = body_x + body_w.saturating_sub(key_chip_w + 10);
    draw_apple_button(
        memory,
        width,
        height,
        key_chip_x,
        body_y + 8,
        key_chip_w,
        24,
        0xFF1A_22_2D,
        0xFF0F_16_20,
    );
    draw_text_styled(
        memory,
        width,
        height,
        &format!("Key {}", key_text),
        key_chip_x + 8,
        body_y + 13,
        1,
        dim,
        font_scale_percent,
        letter_spacing,
    );

    match terminal.active_tab {
        SidebarTab::Term => {
            let line_scale = 2;
            let line_effective_scale =
                effective_text_pixel_scale(line_scale, width, height, font_scale_percent);
            let char_step = text_char_step_with_style(
                line_scale,
                width,
                height,
                font_scale_percent,
                letter_spacing,
            );
            let max_chars = (body_w.saturating_sub(24) / char_step).max(8);
            let mut wrapped = Vec::new();
            for line in &terminal.lines {
                wrapped.extend(wrap_line(line, max_chars));
            }

            let line_step = (8 * line_effective_scale) + 3;
            let max_visible = (body_h.saturating_sub(52) / line_step).max(1);
            let max_offset = wrapped.len().saturating_sub(max_visible);
            let offset = terminal.scrollback_offset.min(max_offset);
            let start = wrapped.len().saturating_sub(max_visible + offset);
            let end = (start + max_visible).min(wrapped.len());
            for (i, line) in wrapped[start..end].iter().enumerate() {
                draw_text_styled(
                    memory,
                    width,
                    height,
                    line,
                    body_x + 14,
                    body_y + 42 + (i * line_step),
                    line_scale,
                    text,
                    font_scale_percent,
                    letter_spacing,
                );
            }

            if max_offset > 0 {
                let rail_x = body_x + body_w.saturating_sub(6);
                let rail_y = body_y + 40;
                let rail_h = body_h.saturating_sub(46).max(24);
                draw_rect(memory, width, height, rail_x, rail_y, 2, rail_h, 0xFF1F_2E_3B);
                let thumb_h = ((rail_h as f32) * (max_visible as f32 / wrapped.len() as f32)) as usize;
                let thumb_h = thumb_h.max(10).min(rail_h);
                let travel = rail_h.saturating_sub(thumb_h);
                let thumb_y = rail_y + ((travel as f32) * (offset as f32 / max_offset as f32)) as usize;
                draw_rect(memory, width, height, rail_x, thumb_y, 2, thumb_h, accent);
            }

            let prompt_prefix = format!("{} ", terminal.prompt_label());
            let prompt = format!("{}{}", prompt_prefix, terminal.input);
            draw_rect(
                memory,
                width,
                height,
                body_x,
                prompt_y,
                body_w,
                prompt_h,
                0xFF3A_3A_3C,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &prompt,
                body_x + 12,
                prompt_y + 8,
                prompt_scale,
                accent,
                font_scale_percent,
                letter_spacing,
            );

            if (cycles / 24).is_multiple_of(2) {
                let prefix_chars = prompt_prefix.chars().count();
                let cursor_chars = terminal.cursor_pos.min(terminal.input.chars().count());
                let caret_char_index = prefix_chars + cursor_chars;
                let prompt_char_step = text_char_step_with_style(
                    prompt_scale,
                    width,
                    height,
                    font_scale_percent,
                    letter_spacing,
                );
                let caret_x = body_x + 12 + (caret_char_index * prompt_char_step);
                let caret_y = prompt_y + 8;
                let caret_h = (8 * prompt_effective_scale)
                    .min(prompt_h.saturating_sub(6))
                    .max(8);
                let max_caret_x = body_x + body_w.saturating_sub(4);
                if caret_x < max_caret_x {
                    draw_rect(memory, width, height, caret_x, caret_y, 2, caret_h, accent);
                }
            }
        }
        SidebarTab::System => {
            draw_text_styled(
                memory,
                width,
                height,
                "System Overview",
                body_x + 14,
                body_y + 44,
                2,
                text,
                font_scale_percent,
                letter_spacing,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &format!(
                    "CPU {:02}% | Active Cores {}/{}",
                    jdos_metrics.cpu_percent,
                    jdos_metrics.cpu_active_cores,
                    jdos_metrics.cpu_total_cores
                ),
                body_x + 14,
                body_y + 78,
                2,
                dim,
                font_scale_percent,
                letter_spacing,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &format!("Cycles {}", cycles),
                body_x + 14,
                body_y + 106,
                2,
                dim,
                font_scale_percent,
                letter_spacing,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &format!(
                    "Resolution {}",
                    resolution_to_string(
                        terminal.current_resolution.0,
                        terminal.current_resolution.1
                    )
                ),
                body_x + 14,
                body_y + 134,
                2,
                dim,
                font_scale_percent,
                letter_spacing,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &format!(
                    "RAM {:.1}/{:.1} GiB ({}%)",
                    bytes_to_gib(jdos_metrics.ram_used_bytes),
                    bytes_to_gib(jdos_metrics.ram_total_bytes),
                    jdos_metrics.ram_percent()
                ),
                body_x + 14,
                body_y + 162,
                2,
                dim,
                font_scale_percent,
                letter_spacing,
            );

            for (index, (label, bg)) in [
                ("STATUS", 0xFF2A_39_4A),
                ("RESTART", 0xFF5A_4B_29),
                ("SHUTDOWN", 0xFF5A_2A_2A),
            ]
            .iter()
            .enumerate()
            {
                let (btn_x, btn_y, btn_w, btn_h) =
                    terminal_system_button_rect(&layout, width, height, index);
                let button_text_scale = button_label_scale(width, height);
                draw_apple_button(
                    memory,
                    width,
                    height,
                    btn_x,
                    btn_y,
                    btn_w,
                    btn_h,
                    *bg,
                    adjust_argb_rgb(*bg, -20),
                );
                let label_w = text_width_with_style(
                    label,
                    button_text_scale,
                    width,
                    height,
                    font_scale_percent,
                    letter_spacing,
                );
                let label_h = text_pixel_height(button_text_scale, width, height, font_scale_percent);
                draw_text_styled(
                    memory,
                    width,
                    height,
                    label,
                    btn_x + (btn_w.saturating_sub(label_w)) / 2,
                    btn_y + (btn_h.saturating_sub(label_h)) / 2,
                    button_text_scale,
                    text,
                    font_scale_percent,
                    letter_spacing,
                );
            }

            draw_rect(memory, width, height, body_x, prompt_y, body_w, prompt_h, 0xFF2B_34_40);
            draw_text_styled(
                memory,
                width,
                height,
                "Click STATUS, RESTART, or SHUTDOWN",
                body_x + 12,
                prompt_y + 10,
                1,
                accent,
                font_scale_percent,
                letter_spacing,
            );
        }
        SidebarTab::Files => {
            draw_text_styled(
                memory,
                width,
                height,
                "File Browser",
                body_x + 14,
                body_y + 16,
                2,
                text,
                font_scale_percent,
                letter_spacing,
            );
            draw_text_styled(
                memory,
                width,
                height,
                &format!("Current {}", terminal.cwd),
                body_x + 14,
                body_y + 44,
                1,
                dim,
                font_scale_percent,
                letter_spacing,
            );

            let can_go_up = terminal.cwd != "/";
            let (up_x, up_y, up_w, up_h) = terminal_files_up_rect(&layout, width, height);
            let up_bg = if can_go_up { 0xFF2A_39_4A } else { 0xFF1A_22_2D };
            draw_apple_button(
                memory,
                width,
                height,
                up_x,
                up_y,
                up_w,
                up_h,
                up_bg,
                adjust_argb_rgb(up_bg, -18),
            );
            let up_label = if can_go_up { "UP" } else { "ROOT" };
            let button_text_scale = button_label_scale(width, height);
            let up_w_text = text_width_with_style(
                up_label,
                button_text_scale,
                width,
                height,
                font_scale_percent,
                letter_spacing,
            );
            let up_h_text = text_pixel_height(button_text_scale, width, height, font_scale_percent);
            draw_text_styled(
                memory,
                width,
                height,
                up_label,
                up_x + (up_w.saturating_sub(up_w_text)) / 2,
                up_y + (up_h.saturating_sub(up_h_text)) / 2,
                button_text_scale,
                text,
                font_scale_percent,
                letter_spacing,
            );

            let (list_x, list_y, list_w, list_h) = terminal_files_list_rect(&layout, width, height);
            draw_rect(memory, width, height, list_x, list_y, list_w, list_h, 0xFF0A_10_16);
            draw_rect(memory, width, height, list_x, list_y, list_w, 1, panel_border);

            let entries = terminal.fs.list_dir(&terminal.cwd).unwrap_or_default();
            let max_rows = terminal_files_max_rows(&layout, width, height);
            if entries.is_empty() {
                draw_text_styled(
                    memory,
                    width,
                    height,
                    "(empty)",
                    list_x + 8,
                    list_y + 8,
                    1,
                    dim,
                    font_scale_percent,
                    letter_spacing,
                );
            } else {
                for (index, item) in entries.iter().take(max_rows).enumerate() {
                    let (row_x, row_y, row_w, row_h) =
                        terminal_files_row_rect(&layout, width, height, index);
                    let row_bg = if item.ends_with('/') { 0xFF19_2B_38 } else { 0xFF13_1E_29 };
                    draw_rect(memory, width, height, row_x, row_y, row_w, row_h, row_bg);
                    let label = if item.ends_with('/') {
                        format!("[D] {}", item.trim_end_matches('/'))
                    } else {
                        format!("[F] {}", item)
                    };
                    draw_text_styled(
                        memory,
                        width,
                        height,
                        &label,
                        row_x + 8,
                        row_y + 8,
                        1,
                        text,
                        font_scale_percent,
                        letter_spacing,
                    );
                }
                if entries.len() > max_rows {
                    draw_text_styled(
                        memory,
                        width,
                        height,
                        &format!("... {} more", entries.len() - max_rows),
                        list_x + 8,
                        list_y + list_h.saturating_sub(18),
                        1,
                        dim,
                        font_scale_percent,
                        letter_spacing,
                    );
                }
            }

            draw_rect(memory, width, height, body_x, prompt_y, body_w, prompt_h, 0xFF2B_34_40);
            draw_text_styled(
                memory,
                width,
                height,
                "Click folder to enter. Click file to prepare CAT command.",
                body_x + 12,
                prompt_y + 10,
                1,
                accent,
                font_scale_percent,
                letter_spacing,
            );
        }
    }

    if overlay_anim > 0.02 {
        let (overlay_x, overlay_y, overlay_w, overlay_h) =
            terminal_settings_overlay_rect(width, height, overlay_anim);

        draw_rect(
            memory,
            width,
            height,
            overlay_x + 5,
            overlay_y + 5,
            overlay_w,
            overlay_h,
            0xFF05_08_0C,
        );
        draw_rect(
            memory,
            width,
            height,
            overlay_x,
            overlay_y,
            overlay_w,
            overlay_h,
            0xFF1A_24_31,
        );
        draw_rect(
            memory,
            width,
            height,
            overlay_x,
            overlay_y,
            overlay_w,
            34,
            0xFF22_30_40,
        );
        draw_rect(
            memory,
            width,
            height,
            overlay_x,
            overlay_y + 35,
            ((overlay_w.saturating_sub(20) as f32) * overlay_anim) as usize,
            2,
            accent,
        );

        draw_text_styled(
            memory,
            width,
            height,
            "Terminal Settings",
            overlay_x + 14,
            overlay_y + 10,
            2,
            text,
            font_scale_percent,
            letter_spacing,
        );
        let (close_x, close_y, close_w, close_h) =
            terminal_settings_close_rect(width, height, overlay_x, overlay_y, overlay_w);
        draw_apple_button(
            memory,
            width,
            height,
            close_x,
            close_y,
            close_w,
            close_h,
            0xFF2B_3B_4D,
            0xFF1F_2E_3B,
        );
        let close_scale = button_label_scale(width, height);
        let close_h_text = text_pixel_height(close_scale, width, height, font_scale_percent);
        draw_text_styled(
            memory,
            width,
            height,
            "X",
            close_x + (close_w.saturating_sub(text_width_with_style(
                "X",
                close_scale,
                width,
                height,
                font_scale_percent,
                letter_spacing,
            ))) / 2,
            close_y + (close_h.saturating_sub(close_h_text)) / 2,
            close_scale,
            text,
            font_scale_percent,
            letter_spacing,
        );

        let slider_x = overlay_x + 22;
        let slider_w = overlay_w.saturating_sub(44);
        let ui_scale = terminal_button_scale(width, height);
        let slider_h = 10 + (ui_scale.saturating_sub(1) * 4);
        let font_y = overlay_y + 88;
        let spacing_y = overlay_y + 142;
        let font_norm = ((terminal.ui_font_scale_percent.saturating_sub(UI_FONT_SCALE_MIN)) as f32
            / (UI_FONT_SCALE_MAX - UI_FONT_SCALE_MIN) as f32)
            .clamp(0.0, 1.0);
        let spacing_norm = ((terminal.ui_letter_spacing - UI_LETTER_SPACING_MIN) as f32
            / (UI_LETTER_SPACING_MAX - UI_LETTER_SPACING_MIN) as f32)
            .clamp(0.0, 1.0);

        draw_text_styled(
            memory,
            width,
            height,
            &format!("Font Scale {}%", terminal.ui_font_scale_percent),
            slider_x,
            overlay_y + 56,
            2,
            text,
            font_scale_percent,
            letter_spacing,
        );
        draw_rounded_rect(
            memory,
            width,
            height,
            slider_x,
            font_y,
            slider_w,
            slider_h,
            slider_h / 2,
            0xFF2A_39_4A,
        );
        draw_rounded_rect(
            memory,
            width,
            height,
            slider_x,
            font_y,
            ((slider_w as f32) * font_norm) as usize,
            slider_h,
            slider_h / 2,
            accent,
        );

        draw_text_styled(
            memory,
            width,
            height,
            &format!("Letter Spacing {} px", terminal.ui_letter_spacing),
            slider_x,
            overlay_y + 110,
            2,
            text,
            font_scale_percent,
            letter_spacing,
        );
        draw_rounded_rect(
            memory,
            width,
            height,
            slider_x,
            spacing_y,
            slider_w,
            slider_h,
            slider_h / 2,
            0xFF2A_39_4A,
        );
        draw_rounded_rect(
            memory,
            width,
            height,
            slider_x,
            spacing_y,
            ((slider_w as f32) * spacing_norm) as usize,
            slider_h,
            slider_h / 2,
            accent,
        );

        draw_text_styled(
            memory,
            width,
            height,
            "Preview: The quick brown fox 1234567890",
            slider_x,
            overlay_y + 174,
            2,
            0xFF8A_D5_E9,
            font_scale_percent,
            letter_spacing,
        );
        draw_text_styled(
            memory,
            width,
            height,
            "Up/Down font, Left/Right spacing, Enter/Esc close",
            slider_x,
            overlay_y + 204,
            1,
            dim,
            font_scale_percent,
            letter_spacing,
        );
    }
}

impl CPU {
    pub fn new(guest_program: &[u8]) -> Self {
        let mut memory = vec![0; MEMORY_SIZE];
        // Load the JDOS binary into memory starting at address 0
        for (i, &byte) in guest_program.iter().enumerate() {
            memory[i] = byte;
        }
        Self {
            registers: [0; 8],
            pc: 0,
            memory,
        }
    }

    pub fn step(&mut self) -> bool {
        if self.pc as usize >= MEMORY_SIZE {
            return false;
        }
        
        let opcode = self.memory[self.pc as usize];
        match opcode {
            OP_HLT => return false,
            OP_LDI => {
                let reg = self.memory[(self.pc + 1) as usize] as usize;
                let b1 = self.memory[(self.pc + 2) as usize] as u32;
                let b2 = self.memory[(self.pc + 3) as usize] as u32;
                let b3 = self.memory[(self.pc + 4) as usize] as u32;
                let imm = (b1 << 16) | (b2 << 8) | b3;
                self.registers[reg] = imm;
                self.pc += 5;
            }
            OP_STR => {
                let val_reg = self.memory[(self.pc + 1) as usize] as usize;
                let addr_reg = self.memory[(self.pc + 2) as usize] as usize;
                let addr = self.registers[addr_reg] as usize;
                let val = self.registers[val_reg];
                
                // Write 32-bit value to memory (Big Endian for simplicity)
                if addr + 3 < MEMORY_SIZE {
                    self.memory[addr] = (val >> 24) as u8;
                    self.memory[addr + 1] = ((val >> 16) & 0xFF) as u8;
                    self.memory[addr + 2] = ((val >> 8) & 0xFF) as u8;
                    self.memory[addr + 3] = (val & 0xFF) as u8;
                }
                self.pc += 3;
            }
            OP_ADD => {
                let dest = self.memory[(self.pc + 1) as usize] as usize;
                let s1 = self.memory[(self.pc + 2) as usize] as usize;
                let s2 = self.memory[(self.pc + 3) as usize] as usize;
                self.registers[dest] = self.registers[s1].wrapping_add(self.registers[s2]);
                self.pc += 4;
            }
            _ => {
                println!("Unknown opcode 0x{:02X} at PC {}", opcode, self.pc);
                return false;
            }
        }
        true
    }
}

fn main() {
    // JDOS Program (Compiled bytecode for our Custom ISA)
    // Goal: Write a green pixel to the start of the framebuffer (0x100000)
    let guest_os: [u8; 14] = [
        OP_LDI, 0, 0x10, 0x00, 0x00, // LDI R0, 0x100000 (Framebuffer memory address)
        OP_LDI, 1, 0x00, 0xFF, 0x00, // LDI R1, 0x00FF00 (Green color in ARGB)
        OP_STR, 1, 0,                // STR R1, [R0] (Store color into memory)
        OP_HLT,                      // HLT (Halt execution)
    ];

    let mut cpu = CPU::new(&guest_os);
    let mut terminal = TerminalState::new();
    let mut display_width = terminal.current_resolution.0;
    let mut display_height = terminal.current_resolution.1;
    let (mut host_width, mut host_height, mut host_scale) =
        host_window_config(display_width, display_height);
    let mut window = Window::new(
        "JD OS VM",
        host_width,
        host_height,
        WindowOptions { borderless: true, scale: minifb::Scale::FitScreen, ..WindowOptions::default() },
    )
    .expect("Failed to create VM window");
    window.set_position(0, 0);
    window.set_target_fps(60); // limit to 60fps instead of 100% host cpu
    let mut buffer = vec![0u32; host_width * host_height];
    let mut splash_start = Instant::now();
    let mut guest_running = true;
    let mut announced_ready = false;
    let mut header_load_progress: u8 = 0;
    let mut pending_resolution: Option<(usize, usize)> = None;
    let mut pending_shutdown = false;
    let mut pending_restart = false;
    let mut pending_suspend: Option<std::process::Child> = None;
    let mut doom_focus_hint_shown = false;
    let mut left_hold_frames: usize = 0;
    let mut right_hold_frames: usize = 0;
    let mut mouse_left_prev = false;
    let mut jdos_metrics = sample_jdos_metrics(
        0,
        &terminal,
        display_width,
        display_height,
        guest_os.len(),
    );
    let mut cpu_load_last_refresh = Instant::now();
    let mut cpu_busy_frame_accum = Duration::ZERO;
    let mut cpu_busy_frame_samples: u32 = 0;
    cpu.memory[SYS_INFO_OFFSET] = jdos_metrics.cpu_percent;

    // VM Monitor GUI Loop
    let mut cycles = 0;
    while window.is_open() && !window.is_key_down(Key::Escape) {
        cycles += 1;
        cpu.memory[KBD_OFFSET + 1] = 0;
        terminal.key_down = false;
        let frame_busy_start = Instant::now();
        cpu.memory[SYS_INFO_OFFSET] = jdos_metrics.cpu_percent;

        let shift_down = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);

        let splash_done = splash_start.elapsed() >= SPLASH_DURATION;
        let mouse_left_down = window.get_mouse_down(MouseButton::Left);
        let mouse_pos_render = window.get_mouse_pos(MouseMode::Clamp).map(|(mx, my)| {
            let host_x = mx.max(0.0) as usize;
            let host_y = my.max(0.0) as usize;
            (
                host_x
                    .saturating_mul(host_scale)
                    .min(display_width.saturating_sub(1)),
                host_y
                    .saturating_mul(host_scale)
                    .min(display_height.saturating_sub(1)),
            )
        });
        let mouse_wheel = window.get_scroll_wheel();

        if splash_done {
            if let Some((_wheel_x, wheel_y)) = mouse_wheel {
                if terminal.active_tab == SidebarTab::Term
                    && !terminal.ui_settings_open
                    && wheel_y.abs() > 0.01
                {
                    let step = (wheel_y.abs().round() as usize).max(1) * 3;
                    if wheel_y > 0.0 {
                        terminal.scrollback_offset = terminal.scrollback_offset.saturating_add(step);
                    } else {
                        terminal.scrollback_offset = terminal.scrollback_offset.saturating_sub(step);
                    }
                }
            }

            if mouse_left_down && !mouse_left_prev {
                if let Some((mx, my)) = mouse_pos_render {
                    let layout = terminal_layout(
                        display_width,
                        display_height,
                        terminal.ui_font_scale_percent,
                    );
                    let prompt_char_step = text_char_step_with_style(
                        2,
                        display_width,
                        display_height,
                        terminal.ui_font_scale_percent,
                        terminal.ui_letter_spacing,
                    );

                    let (icon_x, icon_y, icon_w, icon_h) =
                        terminal_settings_icon_rect(display_width, display_height);

                    if point_in_rect(mx, my, icon_x, icon_y, icon_w, icon_h) {
                        terminal.ui_settings_open = !terminal.ui_settings_open;
                    } else {
                        let mut tab_clicked = false;
                        for (index, tab) in SidebarTab::all().iter().enumerate() {
                            let (tab_x, tab_y, tab_w, tab_h) = terminal_sidebar_tab_rect(&layout, index);
                            if point_in_rect(mx, my, tab_x, tab_y, tab_w, tab_h) {
                                terminal.active_tab = *tab;
                                terminal.ui_settings_open = false;
                                tab_clicked = true;
                                break;
                            }
                        }

                        if !tab_clicked && terminal.ui_settings_open {
                            let (overlay_x, overlay_y, overlay_w, overlay_h) =
                                terminal_settings_overlay_rect(
                                    display_width,
                                    display_height,
                                    terminal.ui_settings_anim,
                                );
                            let ui_scale = terminal_button_scale(display_width, display_height);
                            let (close_x, close_y, close_w, close_h) = terminal_settings_close_rect(
                                display_width,
                                display_height,
                                overlay_x,
                                overlay_y,
                                overlay_w,
                            );
                            let slider_x = overlay_x + 22;
                            let slider_w = overlay_w.saturating_sub(44);
                            let font_y = overlay_y + 88;
                            let spacing_y = overlay_y + 142;
                            let slider_h = 10 + (ui_scale.saturating_sub(1) * 4);
                            let mut changed = false;

                            if point_in_rect(mx, my, close_x, close_y, close_w, close_h) {
                                terminal.ui_settings_open = false;
                            } else if point_in_rect(mx, my, slider_x, font_y, slider_w, slider_h) {
                                let ratio = (mx.saturating_sub(slider_x) as f32
                                    / slider_w.max(1) as f32)
                                    .clamp(0.0, 1.0);
                                let next = UI_FONT_SCALE_MIN
                                    + ((UI_FONT_SCALE_MAX - UI_FONT_SCALE_MIN) as f32 * ratio)
                                        .round() as usize;
                                if terminal.ui_font_scale_percent != next {
                                    terminal.ui_font_scale_percent = next;
                                    changed = true;
                                }
                            } else if point_in_rect(mx, my, slider_x, spacing_y, slider_w, slider_h) {
                                let ratio = (mx.saturating_sub(slider_x) as f32
                                    / slider_w.max(1) as f32)
                                    .clamp(0.0, 1.0);
                                let span = (UI_LETTER_SPACING_MAX - UI_LETTER_SPACING_MIN) as f32;
                                let next = UI_LETTER_SPACING_MIN + (span * ratio).round() as i32;
                                if terminal.ui_letter_spacing != next {
                                    terminal.ui_letter_spacing = next;
                                    changed = true;
                                }
                            } else if !point_in_rect(mx, my, overlay_x, overlay_y, overlay_w, overlay_h)
                            {
                                terminal.ui_settings_open = false;
                            }

                            if changed {
                                persist_display_settings_or_report(&mut terminal);
                            }
                        } else if !tab_clicked {
                            match terminal.active_tab {
                                SidebarTab::Term => {
                                    if point_in_rect(
                                        mx,
                                        my,
                                        layout.body_x,
                                        layout.prompt_y,
                                        layout.body_w,
                                        layout.prompt_h,
                                    ) {
                                        let prompt_prefix = format!("{} ", terminal.prompt_label());
                                        let prefix_chars = prompt_prefix.chars().count();
                                        let input_chars = terminal.input.chars().count();
                                        let rel_x = mx.saturating_sub(layout.body_x + 12);
                                        let char_index = rel_x / prompt_char_step.max(1);
                                        terminal.cursor_pos =
                                            char_index.saturating_sub(prefix_chars).min(input_chars);
                                        terminal.history_cursor = None;
                                    }
                                }
                                SidebarTab::System => {
                                    for (index, command) in ["status", "restart", "shutdown"]
                                        .iter()
                                        .enumerate()
                                    {
                                        let (btn_x, btn_y, btn_w, btn_h) =
                                            terminal_system_button_rect(
                                                &layout,
                                                display_width,
                                                display_height,
                                                index,
                                            );
                                        if point_in_rect(mx, my, btn_x, btn_y, btn_w, btn_h) {
                                            let action = execute_command(
                                                &mut terminal,
                                                command,
                                                cycles,
                                                &jdos_metrics,
                                            );
                                            apply_shell_action(
                                                action,
                                                &mut pending_resolution,
                                                &mut pending_shutdown,
                                                &mut pending_restart,
                                                &mut pending_suspend,
                                            );
                                            break;
                                        }
                                    }
                                }
                                SidebarTab::Files => {
                                    let (up_x, up_y, up_w, up_h) =
                                        terminal_files_up_rect(&layout, display_width, display_height);
                                    if point_in_rect(mx, my, up_x, up_y, up_w, up_h)
                                        && terminal.cwd != "/"
                                    {
                                        terminal.cwd = VirtualFs::parent_of(&terminal.cwd);
                                    } else {
                                        let entries = terminal.fs.list_dir(&terminal.cwd).unwrap_or_default();
                                        let max_rows =
                                            terminal_files_max_rows(&layout, display_width, display_height);
                                        for (index, item) in entries.iter().take(max_rows).enumerate() {
                                            let (row_x, row_y, row_w, row_h) =
                                                terminal_files_row_rect(
                                                    &layout,
                                                    display_width,
                                                    display_height,
                                                    index,
                                                );
                                            if point_in_rect(mx, my, row_x, row_y, row_w, row_h) {
                                                if item.ends_with('/') {
                                                    terminal.cwd = VirtualFs::normalize_path(
                                                        &terminal.cwd,
                                                        item.trim_end_matches('/'),
                                                    );
                                                } else {
                                                    terminal.input = format!("cat {}", item);
                                                    terminal.cursor_pos = terminal.input.chars().count();
                                                    terminal.history_cursor = None;
                                                    terminal.active_tab = SidebarTab::Term;
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
            // Capture keyboard input
            for key in window.get_keys_pressed(minifb::KeyRepeat::No) {
                let ascii = key_to_ascii(key, shift_down);
                if let Some(a) = ascii {
                    cpu.memory[KBD_OFFSET] = a;
                    cpu.memory[KBD_OFFSET + 1] = 1; // Key down flag
                    terminal.last_key = a;
                    terminal.key_down = true;
                }

                if !splash_done {
                    continue;
                }

                if terminal.ui_settings_open {
                    let mut changed = false;
                    match key {
                        Key::Enter | Key::Escape => {
                            terminal.ui_settings_open = false;
                        }
                        Key::Up => {
                            terminal.ui_font_scale_percent =
                                (terminal.ui_font_scale_percent + 5).min(UI_FONT_SCALE_MAX);
                            changed = true;
                        }
                        Key::Down => {
                            terminal.ui_font_scale_percent = terminal
                                .ui_font_scale_percent
                                .saturating_sub(5)
                                .max(UI_FONT_SCALE_MIN);
                            changed = true;
                        }
                        Key::Left => {
                            terminal.ui_letter_spacing =
                                (terminal.ui_letter_spacing - 1).max(UI_LETTER_SPACING_MIN);
                            changed = true;
                        }
                        Key::Right => {
                            terminal.ui_letter_spacing =
                                (terminal.ui_letter_spacing + 1).min(UI_LETTER_SPACING_MAX);
                            changed = true;
                        }
                        _ => {}
                    }
                    if changed {
                        persist_display_settings_or_report(&mut terminal);
                    }
                    continue;
                }

                if terminal.active_tab != SidebarTab::Term {
                    continue;
                }

                match key {
                Key::Enter => {
                    let command = terminal.input.clone();
                    terminal.input.clear();
                    terminal.cursor_pos = 0;
                    terminal.history_cursor = None;
                    terminal.scrollback_offset = 0;
                    let trimmed = command.trim();
                    if !trimmed.is_empty() {
                        terminal.command_history.push(trimmed.to_string());
                        if terminal.command_history.len() > 200 {
                            let trim = terminal.command_history.len() - 200;
                            terminal.command_history.drain(0..trim);
                        }
                    }
                    let action = execute_command(&mut terminal, &command, cycles, &jdos_metrics);
                    apply_shell_action(
                        action,
                        &mut pending_resolution,
                        &mut pending_shutdown,
                        &mut pending_restart,
                        &mut pending_suspend,
                    );
                }
                Key::Backspace => {
                    if terminal.cursor_pos > 0 {
                        let mut chars: Vec<char> = terminal.input.chars().collect();
                        chars.remove(terminal.cursor_pos - 1);
                        terminal.input = chars.into_iter().collect();
                        terminal.cursor_pos -= 1;
                    }
                    terminal.history_cursor = None;
                    terminal.scrollback_offset = 0;
                }
                Key::Left => {
                    terminal.cursor_pos = terminal.cursor_pos.saturating_sub(1);
                }
                Key::Right => {
                    terminal.cursor_pos = (terminal.cursor_pos + 1).min(terminal.input.chars().count());
                }
                Key::Up => {
                    if !terminal.command_history.is_empty() {
                        let next = match terminal.history_cursor {
                            None => terminal.command_history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i.saturating_sub(1),
                        };
                        terminal.history_cursor = Some(next);
                        terminal.input = terminal.command_history[next].clone();
                        terminal.cursor_pos = terminal.input.chars().count();
                    }
                }
                Key::Down => {
                    if let Some(i) = terminal.history_cursor {
                        if i + 1 < terminal.command_history.len() {
                            let next = i + 1;
                            terminal.history_cursor = Some(next);
                            terminal.input = terminal.command_history[next].clone();
                            terminal.cursor_pos = terminal.input.chars().count();
                        } else {
                            terminal.history_cursor = None;
                            terminal.input.clear();
                            terminal.cursor_pos = 0;
                        }
                    }
                }
                _ => {
                    if let Some(ch) = key_to_input_char(key, shift_down) {
                        if terminal.input.chars().count() < MAX_INPUT_LEN {
                            let mut chars: Vec<char> = terminal.input.chars().collect();
                            chars.insert(terminal.cursor_pos, ch);
                            terminal.input = chars.into_iter().collect();
                            terminal.cursor_pos += 1;
                            terminal.history_cursor = None;
                            terminal.scrollback_offset = 0;
                        }
                    }
                }
            } // end match key
            } // end for key

            if splash_done && !terminal.ui_settings_open && terminal.active_tab == SidebarTab::Term {
                if window.is_key_down(Key::Left) {
                    left_hold_frames = left_hold_frames.saturating_add(1);
                    if left_hold_frames > CURSOR_HOLD_DELAY_FRAMES
                        && (left_hold_frames - CURSOR_HOLD_DELAY_FRAMES)
                            % CURSOR_HOLD_REPEAT_FRAMES
                            == 0
                    {
                        terminal.cursor_pos = terminal.cursor_pos.saturating_sub(1);
                        terminal.history_cursor = None;
                    }
                } else {
                    left_hold_frames = 0;
                }

                if window.is_key_down(Key::Right) {
                    right_hold_frames = right_hold_frames.saturating_add(1);
                    if right_hold_frames > CURSOR_HOLD_DELAY_FRAMES
                        && (right_hold_frames - CURSOR_HOLD_DELAY_FRAMES)
                            % CURSOR_HOLD_REPEAT_FRAMES
                            == 0
                    {
                        terminal.cursor_pos =
                            (terminal.cursor_pos + 1).min(terminal.input.chars().count());
                        terminal.history_cursor = None;
                    }
                } else {
                    right_hold_frames = 0;
                }
            } else {
                left_hold_frames = 0;
                right_hold_frames = 0;
            }
        // Close keyboard/mouse input handling

        let target_settings_anim = if terminal.ui_settings_open { 1.0 } else { 0.0 };
        terminal.ui_settings_anim +=
            (target_settings_anim - terminal.ui_settings_anim) * UI_SETTINGS_ANIM_EASING;
        if (terminal.ui_settings_anim - target_settings_anim).abs() < 0.01 {
            terminal.ui_settings_anim = target_settings_anim;
        }
        mouse_left_prev = mouse_left_down;

        if pending_shutdown {
            break;
        }

        if let Some(mut child) = pending_suspend.take() {
            match child.try_wait() {
                Ok(Some(_status)) => {
                    // Game finished!
                    window.set_target_fps(60);
                    terminal.input.clear();
                    terminal.cursor_pos = 0;
                    doom_focus_hint_shown = false;
                    push_terminal_line(&mut terminal, "Game closed. Resumed OS.");
                }
                Ok(None) => {
                    // Game is still running
                    window.set_target_fps(10); // Throttle JDOS to save resources
                    if !doom_focus_hint_shown {
                        push_terminal_line(
                            &mut terminal,
                            "DOOM is running in a separate window. If hidden, press Cmd+Tab and select Rusty Doom.",
                        );
                        doom_focus_hint_shown = true;
                    }
                    pending_suspend = Some(child);
                }
                Err(e) => {
                    push_terminal_line(&mut terminal, &format!("Wait error: {}", e));
                    window.set_target_fps(60);
                    doom_focus_hint_shown = false;
                }
            }
        }

        if pending_restart {
            cpu = CPU::new(&guest_os);
            terminal = TerminalState::new();
            terminal.current_resolution = (display_width, display_height);
            persist_display_settings_or_report(&mut terminal);
            if !terminal
                .available_resolutions
                .contains(&terminal.current_resolution)
            {
                terminal.available_resolutions.push(terminal.current_resolution);
                terminal.available_resolutions.sort_unstable();
            }
            guest_running = true;
            announced_ready = false;
            header_load_progress = 0;
            splash_start = Instant::now();
            left_hold_frames = 0;
            right_hold_frames = 0;
            pending_restart = false;
            pending_resolution = None;
            continue;
        }

        if let Some((new_w, new_h)) = pending_resolution.take() {
            display_width = new_w;
            display_height = new_h;
            (host_width, host_height, host_scale) = host_window_config(display_width, display_height);
            buffer = vec![0u32; host_width * host_height];
            window = Window::new(
                "JD OS VM",
                host_width,
                host_height,
                WindowOptions { borderless: true, scale: minifb::Scale::FitScreen, ..WindowOptions::default() },
            )
            .expect("Failed to recreate VM window for new resolution");
            window.set_position(0, 0);
            window.set_target_fps(60);
            continue;
        }

        if !splash_done {
            let progress = splash_start.elapsed().as_secs_f32() / SPLASH_DURATION.as_secs_f32();
            draw_splash_screen(&mut cpu.memory, display_width, display_height, progress);
        } else {
            if !announced_ready {
                push_terminal_line(&mut terminal, "Boot complete. Terminal online.");
                push_terminal_line(&mut terminal, "Try commands: HELP, INFO, STATUS, ABOUT");
                announced_ready = true;
            }

            if guest_running {
                guest_running = cpu.step();
            }

            if header_load_progress < 100 {
                header_load_progress = header_load_progress.saturating_add(2);
                if header_load_progress > 100 {
                    header_load_progress = 100;
                }
            }

            draw_terminal_screen(
                &mut cpu.memory,
                display_width,
                display_height,
                cycles,
                header_load_progress,
                &jdos_metrics,
                &terminal,
            );
        }

        // Map VM framebuffer to host window buffer with automatic retina downscale.
        if host_scale == 1 {
            let fb_slice = &cpu.memory[FB_OFFSET..FB_OFFSET + (display_width * display_height * 4)];
            for (i, chunk) in fb_slice.chunks_exact(4).enumerate() {
                buffer[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        } else {
            for y in 0..host_height {
                let src_y = (y * host_scale).min(display_height - 1);
                let row_base = FB_OFFSET + (src_y * display_width * 4);
                let dst_row = y * host_width;
                for x in 0..host_width {
                    let src_x = (x * host_scale).min(display_width - 1);
                    let mem_idx = row_base + (src_x * 4);
                    let a = cpu.memory[mem_idx] as u32;
                    let r = cpu.memory[mem_idx + 1] as u32;
                    let g = cpu.memory[mem_idx + 2] as u32;
                    let b = cpu.memory[mem_idx + 3] as u32;
                    buffer[dst_row + x] = (a << 24) | (r << 16) | (g << 8) | b;
                }
            }
        }
        
        let frame_busy = frame_busy_start.elapsed();
        cpu_busy_frame_accum = cpu_busy_frame_accum.saturating_add(frame_busy);
        cpu_busy_frame_samples = cpu_busy_frame_samples.saturating_add(1);

        if cpu_load_last_refresh.elapsed() >= CPU_USAGE_SAMPLE_INTERVAL && cpu_busy_frame_samples > 0 {
            let avg_busy = average_duration(cpu_busy_frame_accum, cpu_busy_frame_samples);
            let cpu_percent = jdos_cpu_percent_from_busy_frame(avg_busy);
            jdos_metrics = sample_jdos_metrics(
                cpu_percent,
                &terminal,
                display_width,
                display_height,
                guest_os.len(),
            );
            cpu.memory[SYS_INFO_OFFSET] = jdos_metrics.cpu_percent;
            cpu_busy_frame_accum = Duration::ZERO;
            cpu_busy_frame_samples = 0;
            cpu_load_last_refresh = Instant::now();
        }

        window
            .update_with_buffer(&buffer, host_width, host_height)
            .unwrap();
    }
}
