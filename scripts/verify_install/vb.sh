# Visual Basic: NuGet package Datamunge.VisualBasic (see dotnet_common.sh).
DOTNET_LANG=vb DOTNET_PROJECT=src/datamungevb/Datamunge.vbproj DOTNET_PACKAGE=Datamunge.VisualBasic
DOTNET_NATIVE=datamunge_vb.so DOTNET_EXT=vbproj
DOTNET_SMOKE='Imports Datamunge
Module Program
    Sub Main()
        Dim p As New Polynomial(New Double() {-1, 0, 1})
        System.Console.WriteLine(p.ToTex("h"))
        p.Dispose()
    End Sub
End Module'
# shellcheck source=dotnet_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/dotnet_common.sh"
