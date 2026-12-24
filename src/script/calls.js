// `runidbg-cli calls`: loads a library the way `System.loadLibrary` does, with the call log on.
const [lib, dir, pkg, options] = args;
// The libraries it needs usually lie beside it.
const emu = Emu.create({ packageName: pkg, searchPaths: [dir] });
emu.calls.start(JSON.parse(options));
let failed = null;
try {
  emu.jniOnLoad(emu.load(lib));
} catch (e) {
  // The calls up to a crash are what one looks for: end the log before the message.
  failed = e;
}
console.error(`${emu.calls.stop()} lines`);
if (failed) throw failed;
