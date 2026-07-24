' openfusion server autostart — launches scripts\openfusion-startup.bat hidden at logon.
' Place in shell:startup. Pattern matches Hermes_Gateway.vbs.
Option Explicit
Dim fso, sh, appDir, batPath
appDir = "D:\openfusion"
batPath = appDir & "\scripts\openfusion-startup.bat"

Set fso = CreateObject("Scripting.FileSystemObject")
If Not fso.FileExists(batPath) Then WScript.Quit 0

Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = appDir
' 0 = hidden window, False = don't wait
sh.Run "cmd.exe /c """ & batPath & """", 0, False
