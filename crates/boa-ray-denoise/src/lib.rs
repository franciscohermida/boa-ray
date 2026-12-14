//! Denoising with Intel Open Image Denoise (OIDN), loaded at run time.
//!
//! boa-ray links nothing at build time: it looks for OIDN's shared library when asked to denoise, so a
//! build without it still renders, and any OIDN 2 build works (Blender ships one). Where it looks, in
//! order:
//!
//! 1. `BOA_RAY_OIDN`: the library file, or the folder holding it;
//! 2. the system's library search path;
//! 3. on Windows, Blender's installs (`Program Files/Blender Foundation/*/blender.shared`), newest first.
//!
//! The filter is OIDN's `RT` for path-traced images, in HDR mode, with optional albedo and normal
//! guides. Guides must be noise-free (boa-ray's first-hit guides are), so they're passed as clean.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub type Rgb = [f32; 3];

/// OIDN's filter quality. With clean guides, `High` runs the large network (`rt_hdr_calb_cnrm_large`)
/// and `Balanced` the base one, about 4x cheaper: the browser's "high" and "fast" models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Balanced,
    High,
}

/// Denoises a linear HDR image at [`Quality::High`]. `albedo` and `normal` guide the filter when
/// given; OIDN accepts a normal guide only with an albedo guide, so `normal` is ignored without
/// `albedo`.
pub fn denoise(
    width: usize,
    height: usize,
    color: &[Rgb],
    albedo: Option<&[Rgb]>,
    normal: Option<&[Rgb]>,
) -> Result<Vec<Rgb>, String> {
    denoise_at(Quality::High, width, height, color, albedo, normal)
}

/// [`denoise`] at a chosen quality.
pub fn denoise_at(
    quality: Quality,
    width: usize,
    height: usize,
    color: &[Rgb],
    albedo: Option<&[Rgb]>,
    normal: Option<&[Rgb]>,
) -> Result<Vec<Rgb>, String> {
    let n = width * height;
    if color.len() != n {
        return Err(format!(
            "{} pixels for a {width}x{height} image",
            color.len()
        ));
    }
    let api = api()?;
    let mut output = vec![[0.0f32; 3]; n];
    let bytes = n * std::mem::size_of::<Rgb>();
    // SAFETY: the function pointers come from OIDN's library with the prototypes of its oidn.h; every
    // image is width x height packed float3, copied into and out of OIDN's own buffers (the default
    // device may be a GPU, which can't read host memory).
    unsafe {
        let device = (api.new_device)(DEVICE_TYPE_DEFAULT);
        if device.is_null() {
            return Err("OIDN couldn't create a device".into());
        }
        (api.commit_device)(device);
        let result = (|| {
            api.check(device)?;
            let filter = (api.new_filter)(device, c"RT".as_ptr());
            api.check(device)?;
            let mut buffers = Vec::new();
            let mut image = |name: &CStr, px: Option<&[Rgb]>| -> Result<Handle, String> {
                let buffer = (api.new_buffer)(device, bytes);
                api.check(device)?;
                buffers.push(buffer);
                if let Some(px) = px {
                    (api.write_buffer)(buffer, 0, bytes, px.as_ptr() as *const c_void);
                }
                (api.set_filter_image)(
                    filter,
                    name.as_ptr(),
                    buffer,
                    FORMAT_FLOAT3,
                    width,
                    height,
                    0,
                    0,
                    0,
                );
                Ok(buffer)
            };
            let run = (|| {
                image(c"color", Some(color))?;
                if let Some(a) = albedo.filter(|a| a.len() == n) {
                    image(c"albedo", Some(a))?;
                    if let Some(nm) = normal.filter(|nm| nm.len() == n) {
                        image(c"normal", Some(nm))?;
                    }
                    (api.set_filter_bool)(filter, c"cleanAux".as_ptr(), true);
                }
                image(c"output", None)
            })();
            (api.set_filter_bool)(filter, c"hdr".as_ptr(), true);
            let quality = match quality {
                Quality::Balanced => QUALITY_BALANCED,
                Quality::High => QUALITY_HIGH,
            };
            (api.set_filter_int)(filter, c"quality".as_ptr(), quality);
            (api.commit_filter)(filter);
            let r = run.and_then(|out| {
                api.check(device)?;
                (api.execute_filter)(filter);
                api.check(device)?;
                (api.read_buffer)(out, 0, bytes, output.as_mut_ptr() as *mut c_void);
                api.check(device)
            });
            (api.release_filter)(filter);
            for b in buffers {
                (api.release_buffer)(b);
            }
            r
        })();
        (api.release_device)(device);
        result?;
    }
    Ok(output)
}

/// Whether OIDN can be loaded, and from where (or why not).
pub fn available() -> Result<&'static Path, String> {
    api().map(|a| a.path.as_path())
}

const DEVICE_TYPE_DEFAULT: i32 = 0;
const FORMAT_FLOAT3: i32 = 3;
const QUALITY_BALANCED: i32 = 5;
const QUALITY_HIGH: i32 = 6;

type Handle = *mut c_void;

struct Api {
    path: PathBuf,
    new_device: unsafe extern "C" fn(i32) -> Handle,
    commit_device: unsafe extern "C" fn(Handle),
    get_device_error: unsafe extern "C" fn(Handle, *mut *const c_char) -> i32,
    release_device: unsafe extern "C" fn(Handle),
    new_filter: unsafe extern "C" fn(Handle, *const c_char) -> Handle,
    new_buffer: unsafe extern "C" fn(Handle, usize) -> Handle,
    write_buffer: unsafe extern "C" fn(Handle, usize, usize, *const c_void),
    read_buffer: unsafe extern "C" fn(Handle, usize, usize, *mut c_void),
    release_buffer: unsafe extern "C" fn(Handle),
    #[allow(clippy::type_complexity)]
    set_filter_image:
        unsafe extern "C" fn(Handle, *const c_char, Handle, i32, usize, usize, usize, usize, usize),
    set_filter_bool: unsafe extern "C" fn(Handle, *const c_char, bool),
    set_filter_int: unsafe extern "C" fn(Handle, *const c_char, i32),
    commit_filter: unsafe extern "C" fn(Handle),
    execute_filter: unsafe extern "C" fn(Handle),
    release_filter: unsafe extern "C" fn(Handle),
}

// The library stays loaded for the process; its functions are thread-safe per OIDN's documentation.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    /// OIDN's last error on the device, as a Rust error.
    unsafe fn check(&self, device: Handle) -> Result<(), String> {
        let mut message: *const c_char = std::ptr::null();
        let code = unsafe { (self.get_device_error)(device, &mut message) };
        if code == 0 {
            return Ok(());
        }
        let text = if message.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned()
        };
        Err(format!("OIDN error {code}: {text}"))
    }
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(load).as_ref().map_err(Clone::clone)
}

fn load() -> Result<Api, String> {
    let mut tried = Vec::new();
    for candidate in candidates() {
        let Some(lib) = sys::open(&candidate) else {
            tried.push(candidate.display().to_string());
            continue;
        };
        let sym = |name: &str| -> Result<*mut c_void, String> {
            let c = CString::new(name).unwrap();
            let p = sys::symbol(lib, &c);
            if p.is_null() {
                Err(format!("{} has no {name}", candidate.display()))
            } else {
                Ok(p)
            }
        };
        // SAFETY: each symbol is cast to the prototype oidn.h declares for it
        unsafe {
            return Ok(Api {
                new_device: fn_ptr(sym("oidnNewDevice")?),
                commit_device: fn_ptr(sym("oidnCommitDevice")?),
                get_device_error: fn_ptr(sym("oidnGetDeviceError")?),
                release_device: fn_ptr(sym("oidnReleaseDevice")?),
                new_filter: fn_ptr(sym("oidnNewFilter")?),
                new_buffer: fn_ptr(sym("oidnNewBuffer")?),
                write_buffer: fn_ptr(sym("oidnWriteBuffer")?),
                read_buffer: fn_ptr(sym("oidnReadBuffer")?),
                release_buffer: fn_ptr(sym("oidnReleaseBuffer")?),
                set_filter_image: fn_ptr(sym("oidnSetFilterImage")?),
                set_filter_bool: fn_ptr(sym("oidnSetFilterBool")?),
                set_filter_int: fn_ptr(sym("oidnSetFilterInt")?),
                commit_filter: fn_ptr(sym("oidnCommitFilter")?),
                execute_filter: fn_ptr(sym("oidnExecuteFilter")?),
                release_filter: fn_ptr(sym("oidnReleaseFilter")?),
                path: candidate,
            });
        }
    }
    Err(format!(
        "Open Image Denoise wasn't found (tried {}); set BOA_RAY_OIDN to its library or folder",
        tried.join(", ")
    ))
}

/// A symbol as the function pointer type it's stored in.
///
/// # Safety
/// `F` must be a function pointer type matching the symbol's C prototype.
unsafe fn fn_ptr<F: Copy>(p: *mut c_void) -> F {
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    unsafe { std::mem::transmute_copy(&p) }
}

#[cfg(windows)]
const NAMES: &[&str] = &["OpenImageDenoise.dll"];
#[cfg(target_os = "macos")]
const NAMES: &[&str] = &["libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"];
#[cfg(all(unix, not(target_os = "macos")))]
const NAMES: &[&str] = &["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"];

fn candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = std::env::var_os("BOA_RAY_OIDN").map(PathBuf::from) {
        if p.is_dir() {
            out.extend(NAMES.iter().map(|n| p.join(n)));
        } else {
            out.push(p);
        }
    }
    // Bare names: the system's own search
    out.extend(NAMES.iter().map(PathBuf::from));
    #[cfg(windows)]
    {
        let root = Path::new(r"C:\Program Files\Blender Foundation");
        let mut installs: Vec<PathBuf> = std::fs::read_dir(root)
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        // "Blender 5.1" after "Blender 4.3": newest first
        installs.sort_by(|a, b| b.cmp(a));
        out.extend(
            installs
                .into_iter()
                .map(|i| i.join("blender.shared").join(NAMES[0])),
        );
    }
    out
}

#[cfg(windows)]
mod sys {
    use std::ffi::{CStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
    }

    pub fn open(path: &Path) -> Option<*mut c_void> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // A full path loads its dependencies (OIDN's core and device modules, TBB) from its own folder;
        // a bare name uses the standard search, PATH included
        let flags = if path.is_absolute() {
            if !path.is_file() {
                return None;
            }
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        } else {
            0
        };
        let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
        (!h.is_null()).then_some(h)
    }

    pub fn symbol(lib: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { GetProcAddress(lib, name.as_ptr()) }
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub fn open(path: &Path) -> Option<*mut c_void> {
        let c = CString::new(path.as_os_str().as_bytes()).ok()?;
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        (!h.is_null()).then_some(h)
    }

    pub fn symbol(lib: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { dlsym(lib, name.as_ptr()) }
    }
}

/// Nowhere to load a library from (wasm): OIDN is never available.
#[cfg(not(any(windows, unix)))]
mod sys {
    use std::ffi::{CStr, c_void};
    use std::path::Path;

    pub fn open(_: &Path) -> Option<*mut c_void> {
        None
    }

    pub fn symbol(_: *mut c_void, _: &CStr) -> *mut c_void {
        std::ptr::null_mut()
    }
}
