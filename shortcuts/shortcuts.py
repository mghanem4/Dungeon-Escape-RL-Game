from pynput import keyboard
import threading

class KeyState:
    def __init__(self):
        self._pressed = set()
        self._lock = threading.Lock()

    def press(self, k):
        with self._lock:
            self._pressed.add(k)

    def release(self, k):
        with self._lock:
            self._pressed.discard(k)

    def is_pressed(self, k):
        with self._lock:
            return k in self._pressed

    def any_pressed(self):
        with self._lock:
            return bool(self._pressed)

class ShortcutListener:
    def __init__(self):
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()  # non-blocking; spawns a worker thread
        self.keystate = KeyState()

    def on_press(self, key):
        try:
            self.keystate.press(key.char)      # letter keys
        except AttributeError:
            self.keystate.press(str(key))      # special keys like Key.space

    def on_release(self, key):
        try:
            self.keystate.release(key.char)
        except AttributeError:
            self.keystate.release(str(key))

    def stop(self):
        self.listener.stop()
        self.listener.join()   # wait for listener thread to finish

    def pressed_keys(self):
        keys = list(self.keystate._pressed)  # make a copy of currently pressed keys

        self.keystate._pressed.clear()  # clear after reading to avoid repeated processing
        return keys

