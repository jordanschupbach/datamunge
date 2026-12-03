(* Finds the datamunge C++ library for the stubs through pkg-config: the installed one by default,
   or, with DATAMUNGE_USE_SYSTEM_LIB=0, a static one built from the sources in DATAMUNGE_SOURCE_DIR
   by cmake/BuildBundledCore.cmake. Writes the C++ flags and link flags dune reads. *)
module C = Configurator.V1

let () =
  C.main ~name:"datamunge" (fun c ->
      let bundled = Sys.getenv_opt "DATAMUNGE_USE_SYSTEM_LIB" = Some "0" in
      if bundled then begin
        let source =
          match Sys.getenv_opt "DATAMUNGE_SOURCE_DIR" with
          | Some dir -> dir
          | None -> C.die "datamunge: DATAMUNGE_USE_SYSTEM_LIB=0 needs DATAMUNGE_SOURCE_DIR (a datamunge checkout)"
        in
        let prefix = Filename.concat (Sys.getcwd ()) "datamunge-core" in
        let helper = Filename.concat (Filename.concat source "cmake") "BuildBundledCore.cmake" in
        let command =
          Filename.quote_command "cmake"
            [ "-DDATAMUNGE_SOURCE_DIR=" ^ source; "-DDATAMUNGE_CORE_PREFIX=" ^ prefix; "-P"; helper ]
        in
        if Sys.command (command ^ " >&2") <> 0 then C.die "datamunge: building the bundled core failed";
        Unix.putenv "PKG_CONFIG_PATH" (Filename.concat prefix "lib/pkgconfig")
      end;
      let pkg_config args =
        let r = C.Process.run c "pkg-config" (args @ [ "datamunge" ]) in
        if r.exit_code <> 0 then
          C.die "datamunge: pkg-config cannot find datamunge (datamunge.pc on PKG_CONFIG_PATH): %s" r.stderr;
        String.trim r.stdout
      in
      let static = if bundled then [ "--static" ] else [] in
      let cflags = C.Flags.extract_blank_separated_words (pkg_config [ "--cflags" ]) in
      let libs = C.Flags.extract_blank_separated_words (pkg_config (static @ [ "--libs" ])) in
      (* The installed core is a shared library, usually outside the loader's default path. *)
      let rpath =
        if bundled || Sys.win32 then [] else [ "-Wl,-rpath," ^ pkg_config [ "--variable=libdir" ] ]
      in
      let cxx_runtime = if C.ocaml_config_var_exn c "system" = "macosx" then [ "-lc++" ] else [ "-lstdc++" ] in
      C.Flags.write_sexp "cxx_flags.sexp" cflags;
      C.Flags.write_sexp "c_library_flags.sexp" (libs @ rpath @ cxx_runtime))
