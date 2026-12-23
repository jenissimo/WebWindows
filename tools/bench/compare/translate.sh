#!/bin/bash
# Translation time, peak memory and output size of two translator builds over
# Wine's largest DLLs, alternating: translate.sh MAIN_WWT FORK_WWT ROUNDS
set -u
main=$1 fork=$2 rounds=$3
out=$(mktemp -d)
flags="--guest-limit-mb 1024 --mem-traps"
dlls=$(find "$WINE_BUILD/dlls" -path '*/i386-windows/*.dll' -printf '%s %p\n' | sort -rn | awk '{print $2}' | grep -E '/(wined3d|shell32|ole32|opengl32|comctl32|user32|d3dcompiler_47|kernelbase|oleaut32|ntdll)\.dll$')
echo "dll round build seconds peak_mib wasm_bytes"
for r in $(seq "$rounds"); do
  for dll in $dlls; do
    order="main fork"; [ $((r % 2)) = 0 ] && order="fork main"
    for b in $order; do
      if /usr/bin/time -o "$out/t" -f '%e %M' "${!b}" translate "$dll" -o "$out/o.wasm" $flags >/dev/null 2>"$out/err"; then
        read -r s kb < "$out/t"
        echo "$(basename "$dll") $r $b $s $((kb / 1024)) $(stat -c %s "$out/o.wasm")"
      else
        echo "$(basename "$dll") $r $b FAILED $(tail -c 200 "$out/err" | tr '\n' ' ')"
      fi
    done
  done
done | tee "$out/rows"
echo
awk '$4 != "FAILED" && $3 ~ /main|fork/ { k = $1 " " $3; n[k]++; t[k, n[k]] = $4; if ($5 > m[k]) m[k] = $5; w[k] = $6; d[$1] = 1 }
  function med(k,   a, i, j, x, c) { c = n[k]; for (i = 1; i <= c; i++) a[i] = t[k, i]; for (i = 1; i <= c; i++) for (j = i + 1; j <= c; j++) if (a[j] < a[i]) { x = a[i]; a[i] = a[j]; a[j] = x } return a[int((c + 1) / 2)] }
  END { printf "%-20s %9s %9s %7s %9s %9s %11s %11s\n", "median", "main s", "fork s", "speed", "main MiB", "fork MiB", "main wasm", "fork wasm"
    for (x in d) { a = x " main"; b = x " fork"; A = med(a); B = med(b); ta += A; tb += B; printf "%-20s %9.2f %9.2f %6.2fx %9d %9d %11d %11d\n", x, A, B, A / B, m[a], m[b], w[a], w[b] }
    printf "%-20s %9.2f %9.2f %6.2fx\n", "total", ta, tb, ta / tb }' "$out/rows"
echo
gl=$(find "$WINE_BUILD/dlls/opengl32" -path '*/i386-windows/opengl32.dll')
for b in main fork; do
  fail=0
  for i in $(seq 20); do "${!b}" translate "$gl" -o "$out/gl.wasm" $flags >/dev/null 2>"$out/err" || { fail=$((fail + 1)); tail -c 200 "$out/err"; }; done
  echo "opengl32.dll, $b: $fail of 20 translations failed"
done
