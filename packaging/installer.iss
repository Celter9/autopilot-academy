; Inno Setup script: turns the PyInstaller build into one Autopilot-Academy-Setup.exe.
;
;   1. build the app:      buildenv\Scripts\python.exe packaging\build_exe.py
;   2. build the installer: "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\installer.iss
;
; It installs for the current user only (no administrator rights needed), into
; %LOCALAPPDATA%\Programs\Autopilot Academy, with a Start-menu shortcut, an optional
; Desktop shortcut and an uninstaller. The app keeps its models, and the versions you
; train in it, in %LOCALAPPDATA%\Autopilot Academy; uninstalling leaves those alone.

#define AppName "Autopilot Academy"
#define AppVersion "1.0"
#define BuildDir GetEnv("USERPROFILE") + "\autopilot\build"

[Setup]
AppId={{BA92857C-9D82-498C-A051-C53B4DAA0AE5}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Suchit SM
AppPublisherURL=https://github.com/Celter9/autopilot-academy
AppComments=Watch a neural network learn to drive: LiDAR + camera sensor fusion, live.
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#BuildDir}\installer
OutputBaseFilename=Autopilot-Academy-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#AppName}.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#BuildDir}\dist\{#AppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppName}.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "Start {#AppName} now"; Flags: nowait postinstall skipifsilent
