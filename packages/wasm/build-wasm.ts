// Builds crates/boa-ray-wasm for the browser and writes its bindings to src/wasm/ (generated, not in git).
//
//   node build-wasm.ts [--dev]
//
// Needs the wasm32-unknown-unknown target and wasm-bindgen-cli at the crate's pinned version
// (crates/boa-ray-wasm/Cargo.toml).
import { execFileSync } from "node:child_process";
import { homedir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dirname, "..", "..");
const release = !process.argv.includes("--dev");
const env = { ...process.env, PATH: `${join(homedir(), ".cargo", "bin")}${process.platform === "win32" ? ";" : ":"}${process.env.PATH}` };
const run = (command: string, args: string[]) => execFileSync(command, args, { cwd: root, env, stdio: "inherit" });

run("cargo", ["build", "-p", "boa-ray-wasm", "--target", "wasm32-unknown-unknown", ...(release ? ["--profile", "wasm-release"] : [])]);
run("wasm-bindgen", [
  "--target",
  "web",
  "--out-dir",
  join(import.meta.dirname, "src", "wasm"),
  // Where cargo put it: CARGO_TARGET_DIR when set (it packaged a stale build from target/ otherwise)
  join(process.env.CARGO_TARGET_DIR ?? join(root, "target"), "wasm32-unknown-unknown", release ? "wasm-release" : "debug", "boa_ray_wasm.wasm"),
]);
