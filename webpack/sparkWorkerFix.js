// Webpack loader for @sparkjsdev/spark (see next.config.js).
//
// Spark decodes every splat file in a worker, reading it through a stream, and ends with reader.releaseLock().
// Safari 26 can deadlock inside that call: it builds an error object there, and if its garbage collector starts
// at that moment the collector waits for a lock that releaseLock itself holds. The worker then never answers and
// the scene says it is loading forever. It was seen with files over about 100 MB (the collector is most likely to
// run right after such a file was pushed through). The reader is thrown away straight after, so the call is dropped.
module.exports = function sparkWorkerFix(source) {
  const call = 'reader.releaseLock();';
  if (!source.includes(call)) {
    this.emitWarning(new Error('sparkWorkerFix: reader.releaseLock() not found in Spark; check whether the fix is still needed'));
    return source;
  }
  return source.split(call).join('');
};
