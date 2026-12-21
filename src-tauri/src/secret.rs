//! Secretos (token de Hugging Face, claves de buscadores) en el Administrador de
//! credenciales de Windows. En otros sistemas, en un archivo de la carpeta de datos con permisos de usuario.

const PREFIX: &str = "LlamaDesk:";

#[cfg(windows)]
pub fn set(name: &str, value: &str) -> Result<(), String> {
    use windows::core::{HSTRING, PWSTR};
    use windows::Win32::Security::Credentials::{CredDeleteW, CredWriteW, CREDENTIALW, CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC};
    let target = HSTRING::from(format!("{PREFIX}{name}"));
    unsafe {
        if value.is_empty() {
            let _ = CredDeleteW(&target, CRED_TYPE_GENERIC, None);
            return Ok(());
        }
        let mut blob = value.as_bytes().to_vec();
        let mut user: Vec<u16> = "LlamaDesk\0".encode_utf16().collect();
        let cred = CREDENTIALW {
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(target.as_ptr() as *mut u16),
            CredentialBlobSize: blob.len() as u32,
            CredentialBlob: blob.as_mut_ptr(),
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            UserName: PWSTR(user.as_mut_ptr()),
            ..Default::default()
        };
        CredWriteW(&cred, 0).map_err(|e| format!("No se pudo guardar el secreto: {e}"))
    }
}

#[cfg(windows)]
pub fn get(name: &str) -> Option<String> {
    use windows::core::HSTRING;
    use windows::Win32::Security::Credentials::{CredFree, CredReadW, CREDENTIALW, CRED_TYPE_GENERIC};
    let target = HSTRING::from(format!("{PREFIX}{name}"));
    unsafe {
        let mut p: *mut CREDENTIALW = std::ptr::null_mut();
        CredReadW(&target, CRED_TYPE_GENERIC, None, &mut p).ok()?;
        let c = &*p;
        let bytes = std::slice::from_raw_parts(c.CredentialBlob, c.CredentialBlobSize as usize).to_vec();
        CredFree(p as *const core::ffi::c_void);
        String::from_utf8(bytes).ok().filter(|s| !s.is_empty())
    }
}

#[cfg(not(windows))]
fn file(name: &str) -> std::path::PathBuf {
    dirs::data_local_dir().unwrap_or_default().join("LlamaDesk").join("secrets").join(name)
}

#[cfg(not(windows))]
pub fn set(name: &str, value: &str) -> Result<(), String> {
    let f = file(name);
    if value.is_empty() {
        let _ = std::fs::remove_file(&f);
        return Ok(());
    }
    std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&f, value).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn get(name: &str) -> Option<String> {
    std::fs::read_to_string(file(name)).ok().filter(|s| !s.is_empty())
}

pub fn has(name: &str) -> bool {
    get(name).is_some()
}
