// How far a press may move and still be a click (pixels): a finger is less steady than a mouse
const MOUSE_SLACK = 4;
const TOUCH_SLACK = 12;

/**
 * Lets the map be moved from what stands over it. The wheel on a pin or a name goes to the map's canvas, and so does a press
 * that turns into a drag, as if it had begun there; one that stays put is still a click. Returns how to stop
 */
export function passInput(over: HTMLElement, canvas: HTMLElement): () => void {
  const abort = new AbortController();
  const { signal } = abort;
  const presses = new Map<number, PointerEvent>();
  let dragged = false;

  over.addEventListener('wheel', event => {
    event.preventDefault();
    canvas.dispatchEvent(new WheelEvent('wheel', event));
  }, { signal, passive: false });

  over.addEventListener('pointerdown', event => {
    dragged = false;
    presses.set(event.pointerId, event);
  }, { signal });
  window.addEventListener('pointermove', event => {
    const press = presses.get(event.pointerId);
    if (!press) return;
    const slack = press.pointerType === 'mouse' ? MOUSE_SLACK : TOUCH_SLACK;
    if (Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) < slack) return;
    presses.delete(event.pointerId);
    dragged = true;
    canvas.dispatchEvent(new PointerEvent('pointerdown', press));
  }, { signal });
  const end = (event: PointerEvent) => presses.delete(event.pointerId);
  window.addEventListener('pointerup', end, { signal });
  window.addEventListener('pointercancel', end, { signal });

  // The pin moves along with the map, so the drag ends on it, which the browser takes for a click (a keyboard's has no detail)
  over.addEventListener('click', event => {
    if (dragged && event.detail) event.stopPropagation();
  }, { signal, capture: true });
  // Dragging with the right button turns the map
  over.addEventListener('contextmenu', event => event.preventDefault(), { signal });
  return () => abort.abort();
}
