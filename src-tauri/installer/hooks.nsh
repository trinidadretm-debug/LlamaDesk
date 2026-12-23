; Instala el paquete de motores si está junto al instalador.
; NSIS no puede llevar más de 2 GB dentro, así que los motores (~2,7 GB) van en un .zip aparte.
; scripts/build-installer.ps1 genera engines-hash.nsh con el SHA256 del paquete: solo se instala
; exactamente el que se creó junto a este instalador.
!searchparse /file "${TAURIDIR}\..\package.json" `"version": "` APP_VERSION `"`
Caption "Instalación de LlamaDesk ${APP_VERSION}"
UninstallCaption "Desinstalación de LlamaDesk ${APP_VERSION}"

; Actualización directa: con una versión anterior instalada, la bienvenida pasa a la instalación
; encima de la que hay, sin la pantalla de Tauri que propone desinstalar primero ni volver a
; preguntar la carpeta. Con la misma versión o una más nueva se mantiene esa pantalla.
Var DirectUpdate
Var OldVersion
Var WelcomeTitle
Var WelcomeText
Var FinishTitle
!define MUI_WELCOMEPAGE_TITLE "$WelcomeTitle"
!define MUI_WELCOMEPAGE_TEXT "$WelcomeText"
!define MUI_FINISHPAGE_TITLE "$FinishTitle"
!define MUI_CUSTOMFUNCTION_GUIINIT DetectOldVersion
; Valen para la primera página que se inserta: la bienvenida.
!define MUI_PAGE_CUSTOMFUNCTION_SHOW WelcomeShow
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE WelcomeLeave

; Las funciones van en este gancho porque aquí ya existen las definiciones de la plantilla.
!macro NSIS_HOOK_PREFINISHPAGE
  !define MUI_PAGE_CUSTOMFUNCTION_SHOW FinishShow

  Function DetectOldVersion
    StrCpy $DirectUpdate 0
    StrCpy $WelcomeTitle "Bienvenido al instalador de LlamaDesk ${APP_VERSION}"
    StrCpy $WelcomeText "Este programa instalará LlamaDesk ${APP_VERSION} en su equipo.$\r$\n$\r$\nPulse Siguiente para continuar."
    StrCpy $FinishTitle "LlamaDesk ${APP_VERSION} ya está instalado"
    ReadRegStr $OldVersion SHCTX "${UNINSTKEY}" "DisplayVersion"
    ${If} $OldVersion != ""
    ${AndIf} ${FileExists} "$INSTDIR\${MAINBINARYNAME}.exe"
      nsis_tauri_utils::SemverCompare "${VERSION}" $OldVersion
      Pop $0
      ${If} $0 = 1
        StrCpy $DirectUpdate 1
        StrCpy $WelcomeTitle "Actualizar LlamaDesk a la versión ${APP_VERSION}"
        StrCpy $WelcomeText "Tiene instalada la versión $OldVersion. Se actualizará a la ${APP_VERSION} sin desinstalarla.$\r$\n$\r$\nSe conservan sus chats, ajustes, modelos y motores.$\r$\n$\r$\nPulse Actualizar para continuar. Si LlamaDesk está abierto, se le pedirá cerrarlo."
        StrCpy $FinishTitle "LlamaDesk se ha actualizado a la versión ${APP_VERSION}"
      ${EndIf}
    ${EndIf}
  FunctionEnd

  Function WelcomeShow
    ${If} $DirectUpdate = 1
      GetDlgItem $0 $HWNDPARENT 1
      SendMessage $0 ${WM_SETTEXT} 0 "STR:&Actualizar"
    ${EndIf}
  FunctionEnd

  Function WelcomeLeave
    ${If} $DirectUpdate = 1
      ; 2 = ya saltando: el salto puede volver a llamar a esta función.
      StrCpy $DirectUpdate 2
      ; Avanza 4 páginas: reinstalar, carpeta, menú Inicio e instalación.
      SendMessage $HWNDPARENT 0x408 4 0
      Abort
    ${EndIf}
  FunctionEnd

  ; Los accesos directos ya existen: no se ofrece volver a crearlos.
  Function FinishShow
    ${If} $DirectUpdate <> 0
      ; La página anterior puede seguir ahí, oculta: se busca la casilla en todas.
      StrCpy $0 0
      ${Do}
        FindWindow $0 "#32770" "" $HWNDPARENT $0
        ${If} $0 <> 0
          FindWindow $1 "Button" "$(createDesktop)" $0
          ${If} $1 <> 0
            ${NSD_Uncheck} $1
            ShowWindow $1 ${SW_HIDE}
          ${EndIf}
        ${EndIf}
      ${LoopUntil} $0 = 0
    ${EndIf}
  FunctionEnd
!macroend

!macro NSIS_HOOK_PREINSTALL
  ; El mismo modo que usa el actualizador de Tauri: no recrea los accesos directos.
  ${If} $DirectUpdate <> 0
    StrCpy $UpdateMode 1
    DetailPrint "Actualizando LlamaDesk $OldVersion a ${APP_VERSION}..."
  ${EndIf}
!macroend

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
