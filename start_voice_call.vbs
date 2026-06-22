' Double-click this to launch Voice Call with no console window.
' (Use start_voice_call.bat instead if you want to see logs / errors.)
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = dir
sh.Run """" & dir & "\start_voice_call.bat""", 0, False
