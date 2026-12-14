// Writes src/wasm/THIRD-PARTY-LICENSES.txt: every crate compiled into boa_ray_wasm_bg.wasm, with its licence
// expression and the licence files from its own folder (exr's BSD-3-Clause, among others, asks for its notice in
// binaries). Runs after build-wasm.ts; the file ships wherever src/wasm does.
//
//   node build-licences.ts
//
// The list comes from `cargo metadata` for wasm32: boa-ray-wasm's normal dependencies, followed through the resolved
// graph. Build scripts, tests and procedural macros are left out (none of them is in the WebAssembly), and so are the
// workspace's own crates, which are boa-ray's (LICENSE; code they adapt is in THIRD_PARTY_NOTICES.md). A crate with
// no licence file gets the standard text of each licence its expression names, its authors as the copyright
// holders; a licence with no standard text here stops the build, so a gap shows rather than passing silently.
import { execFileSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const root = join(import.meta.dirname, "..", "..");
const crate = "boa-ray-wasm";

interface Package {
  id: string;
  name: string;
  version: string;
  license: string | null;
  authors: string[];
  repository: string | null;
  manifest_path: string;
  source: string | null;
  targets: { kind: string[] }[];
}
interface Node {
  id: string;
  deps: { pkg: string; dep_kinds: { kind: string | null }[] }[];
}

const meta = JSON.parse(
  execFileSync("cargo", ["metadata", "--format-version", "1", "--filter-platform", "wasm32-unknown-unknown"], {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 1 << 28,
  }),
) as { packages: Package[]; resolve: { nodes: Node[] } };
const byId = new Map(meta.packages.map((p) => [p.id, p]));
const nodes = new Map(meta.resolve.nodes.map((n) => [n.id, n]));
const start = meta.packages.find((p) => p.name === crate && p.source === null);
if (!start) throw new Error(`no workspace crate ${crate}`);

const seen = new Set<string>([start.id]);
const queue = [start.id];
while (queue.length) {
  for (const dep of nodes.get(queue.shift()!)?.deps ?? []) {
    if (!dep.dep_kinds.some((k) => k.kind === null) || seen.has(dep.pkg)) continue;
    if (byId.get(dep.pkg)?.targets.some((t) => t.kind.includes("proc-macro"))) continue;
    seen.add(dep.pkg);
    queue.push(dep.pkg);
  }
}
const thirdParty = [...seen]
  .map((id) => byId.get(id)!)
  .filter((p) => p.source !== null)
  .sort((a, b) => a.name.localeCompare(b.name) || a.version.localeCompare(b.version));

const licenceFiles = (p: Package) => {
  const dir = dirname(p.manifest_path);
  return readdirSync(dir)
    .filter((f) => /^(licen[cs]e|copying|notice|unlicense)/i.test(f))
    .sort()
    .map((f) => join(dir, f));
};

/** The standard text of a licence, for a crate that names it but ships no file; the crate's authors hold it. */
function standard(id: string, holders: string): string | undefined {
  switch (id) {
    case "Apache-2.0":
      // The repository's own LICENSE is the Apache License 2.0's text
      return readFileSync(join(root, "LICENSE"), "utf8").trim();
    case "MIT":
      return `MIT License

Copyright (c) ${holders}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;
    case "Zlib":
      return `zlib License

Copyright (c) ${holders}

This software is provided 'as-is', without any express or implied
warranty. In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.`;
  }
}

const out = [
  `Crates compiled into boa-ray's WebAssembly (${crate}), with their licences.`,
  "Generated by packages/wasm/build-licences.ts from cargo metadata.",
  "",
];
for (const p of thirdParty) {
  out.push("=".repeat(80), `${p.name} ${p.version}`, `License: ${p.license ?? "(not declared)"}`);
  if (p.repository) out.push(`Repository: ${p.repository}`);
  const files = licenceFiles(p);
  if (!files.length) {
    const ids = (p.license ?? "").split(/\s+(?:OR|AND|WITH)\s+|[()/]/).map((s) => s.trim()).filter(Boolean);
    const holders = p.authors.length ? p.authors.map((a) => a.replace(/\s*<[^>]*>/, "")).join(", ") : `the ${p.name} authors`;
    const texts = ids.map((id) => [id, standard(id, holders)] as const);
    const missing = texts.filter(([, text]) => !text).map(([id]) => id);
    if (!ids.length || missing.length) throw new Error(`${p.name}: no licence file, and no standard text for ${missing.join(", ") || "(no licence)"}`);
    out.push("", "(the crate ships no licence file; the standard text of each licence its expression names follows)");
    for (const [id, text] of texts) out.push("", `--- ${id}`, "", text!);
  }
  for (const f of files) out.push("", `--- ${f.slice(dirname(p.manifest_path).length + 1)}`, "", readFileSync(f, "utf8").trim());
  out.push("");
}

const dir = join(import.meta.dirname, "src", "wasm");
mkdirSync(dir, { recursive: true });
writeFileSync(join(dir, "THIRD-PARTY-LICENSES.txt"), `${out.join("\n")}\n`);
console.log(`${join(dir, "THIRD-PARTY-LICENSES.txt")}: ${thirdParty.length} crates`);
