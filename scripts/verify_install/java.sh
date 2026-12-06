# Java: `mvn install` the package (src/datamungejava/pom.xml; the JNI library goes into the jar),
# then build and run a fresh Maven consumer that depends on io.github.jordanschupbach:datamunge.
# Plugins are cached in build/m2; the artifact under test is installed fresh into the scratch repo.
supports_bundled() { return 0; }

mvn_cmd() { mvn -B -q -Dmaven.repo.local="$SCRATCH/m2" "$@"; }

mvn_install() {
  [[ -n "${MVN_INSTALLED:-}" ]] && return
  mkdir -p "$ROOT/build/m2" "$SCRATCH/m2"
  # Seed the scratch repository with the cached plugins (not with any datamunge artifact).
  cp -a "$ROOT/build/m2/." "$SCRATCH/m2/" 2>/dev/null || true
  rm -rf "$SCRATCH/m2/io/github/jordanschupbach"
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0
  log "mvn install (src/datamungejava/pom.xml)"
  mvn_cmd -f "$ROOT/src/datamungejava/pom.xml" clean install -Ddatamunge.nativeBuildDir="$SCRATCH/native" \
    >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "mvn install failed"; }
  # Keep downloaded plugins for the next run.
  (cd "$SCRATCH/m2" && find . -path ./io/github/jordanschupbach -prune -o -type f -print | cpio -pdm "$ROOT/build/m2" 2>/dev/null) || true
  JAR="$(ls "$SCRATCH"/m2/io/github/jordanschupbach/datamunge/0.0.1/datamunge-0.0.1.jar)"
  python3 -m zipfile -l "$JAR" | grep -o "datamunge/native/[^ ]*" | grep -q . || die "jar lacks datamunge/native/*"
  log "jar carries $(python3 -m zipfile -l "$JAR" | grep -o 'datamunge/native/[^ ]*' | tr '\n' ' ')"
  MVN_INSTALLED=1
}

verify_install() {
  mvn_install
  unset DATAMUNGE_JAVA_LIBRARY CLASSPATH
  cd "$SCRATCH/consumer"
  mkdir -p src/main/java
  cat >pom.xml <<'XML'
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>example</groupId>
  <artifactId>consumer</artifactId>
  <version>1</version>
  <properties>
    <maven.compiler.release>17</maven.compiler.release>
    <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
  </properties>
  <dependencies>
    <dependency>
      <groupId>io.github.jordanschupbach</groupId>
      <artifactId>datamunge</artifactId>
      <version>0.0.1</version>
    </dependency>
  </dependencies>
  <build>
    <plugins>
      <plugin>
        <groupId>org.codehaus.mojo</groupId>
        <artifactId>exec-maven-plugin</artifactId>
        <version>3.5.0</version>
        <configuration><mainClass>Main</mainClass></configuration>
      </plugin>
    </plugins>
  </build>
</project>
XML
  cat >src/main/java/Main.java <<'JAVA'
public class Main {
    public static void main(String[] args) {
        try (datamunge.Polynomial p = new datamunge.Polynomial(new double[] {-1, 0, 1})) {
            System.out.println(p.toTex("h"));
        }
    }
}
JAVA
  log "mvn compile exec:java (consumer)"
  local out
  out="$(mvn_cmd compile exec:java 2>"$SCRATCH/run.log")" || { cat "$SCRATCH/run.log" | tail -40 >&2; die "consumer failed"; }
  expect_smoke "$out"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local lib
    lib="$(cd "$SCRATCH" && python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); n = next(n for n in z.namelist() if "/native/" in n and not n.endswith("/")); open("jni.so", "wb").write(z.read(n)); print("jni.so")' "$JAR")"
    if ldd "$SCRATCH/$lib" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled JNI library still links a datamunge shared library"; fi
    log "bundled JNI library has no datamunge shared library dependency"
  fi
}

registry_check() {
  mvn_install
  local dir="$SCRATCH/m2/io/github/jordanschupbach/datamunge/0.0.1"
  for f in datamunge-0.0.1.jar datamunge-0.0.1-sources.jar datamunge-0.0.1-javadoc.jar datamunge-0.0.1.pom; do
    [[ -f "$dir/$f" ]] || die "missing $f (Maven Central requires it)"
  done
  for field in '<name>' '<description>' '<url>' '<licenses>' '<developers>' '<scm>'; do
    grep -qF "$field" "$dir/datamunge-0.0.1.pom" || die "POM lacks $field (Maven Central requires it)"
  done
  log "jar, sources, javadoc and POM metadata meet Maven Central's requirements"
}
