// Entry point for docs/vendor/tf.js: TensorFlow.js core with all gradient
// definitions registered and the plain-JavaScript CPU backend (float32).
// Built by `npm run vendor`; the page imports the bundle, not this file.
import { env, setPlatform } from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-core/dist/register_all_gradients";
import "@tensorflow/tfjs-backend-cpu";

export * from "@tensorflow/tfjs-core";

// Browsers get TF's own browser platform. Node (tests/parity.mjs) gets none,
// because the bundle is built without TF's CommonJS Node platform, so give it
// a minimal one from standard globals.
if (!env().platform) {
  setPlatform("standard-globals", {
    fetch: (...args) => fetch(...args),
    now: () => performance.now(),
    encode: (text) => new TextEncoder().encode(text),
    decode: (bytes, encoding) => new TextDecoder(encoding).decode(bytes),
    isTypedArray: (a) => ArrayBuffer.isView(a) && !(a instanceof DataView),
    setTimeoutCustom: (fn, delay) => setTimeout(fn, delay),
  });
}
