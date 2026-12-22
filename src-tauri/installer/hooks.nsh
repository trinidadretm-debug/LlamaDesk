; Instala el paquete de motores si está junto al instalador.
; NSIS no puede llevar más de 2 GB dentro, así que los motores (~2,7 GB) van en un .zip aparte.
; scripts/build-installer.ps1 genera engines-hash.nsh con el SHA256 del paquete: solo se instala
; exactamente el que se creó junto a este instalador.
!searchparse /file "${TAURIDIR}\..\package.json" `"version": "` APP_VERSION `"`
Caption "Instalación de LlamaDesk ${APP_VERSION}"
UninstallCaption "Desinstalación de LlamaDesk ${APP_VERSION}"
!define MUI_WELCOMEPAGE_TITLE "Bienvenido al instalador de LlamaDesk ${APP_VERSION}"
!define MUI_FINISHPAGE_TITLE "LlamaDesk ${APP_VERSION} ya está instalado"

!include /NONFATAL "${TAURIDIR}\installer\engines-hash.nsh"
!define ENGINES_ZIP "LlamaDesk-motores.zip"

!macro NSIS_HOOK_POSTINSTALL
  !ifdef ENGINES_SHA256
    ${If} ${FileExists} "$EXEDIR\${ENGINES_ZIP}"
      DetailPrint "Comprobando el paquete de motores..."
      nsExec::ExecToStack '"$SYSDIR\certutil.exe" -hashfile "$EXEDIR\${ENGINES_ZIP}" SHA256'
      Pop $0
      Pop $1
      ${StrLoc} $2 "$1" "${ENGINES_SHA256}" ">"
      ${If} $0 = 0
      ${AndIf} $2 != ""
        DetailPrint "Instalando los motores de IA (puede tardar unos minutos)..."
        CreateDirectory "$INSTDIR\engine"
        ; El instalador es de 32 bits: el tar de Windows está en Sysnative.
        nsExec::ExecToLog '"$WINDIR\Sysnative\tar.exe" -xf "$EXEDIR\${ENGINES_ZIP}" -C "$INSTDIR\engine"'
        Pop $0
        ${If} $0 = 0
          DetailPrint "Motores instalados."
        ${Else}
          MessageBox MB_ICONEXCLAMATION|MB_OK "No se pudieron instalar los motores (¿falta espacio en el disco?). LlamaDesk se ha instalado: podrás descargarlos en Configuración → Motor." /SD IDOK
        ${EndIf}
      ${Else}
        MessageBox MB_ICONEXCLAMATION|MB_OK "El archivo ${ENGINES_ZIP} está dañado o es de otra versión, y no se ha usado. LlamaDesk se ha instalado: podrás descargar los motores en Configuración → Motor." /SD IDOK
      ${EndIf}
    ${EndIf}
  !endif
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Al actualizar se conservan. Los modelos y motores propios (<usuario>\LlamaDesk) nunca se tocan.
  ${If} $UpdateMode <> 1
    RMDir /r "$INSTDIR\engine"
    RMDir "$INSTDIR"
  ${EndIf}
!macroend
