# C#: NuGet package Datamunge (see dotnet_common.sh).
DOTNET_LANG=csharp DOTNET_PROJECT=src/datamungecsharp/Datamunge.csproj DOTNET_PACKAGE=Datamunge
DOTNET_NATIVE=datamunge_csharp.so DOTNET_EXT=csproj
DOTNET_SMOKE='using Datamunge;
var p = new Polynomial(new double[] { -1, 0, 1 });
System.Console.WriteLine(p.ToTex("h"));
p.Dispose();'
# shellcheck source=dotnet_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/dotnet_common.sh"
