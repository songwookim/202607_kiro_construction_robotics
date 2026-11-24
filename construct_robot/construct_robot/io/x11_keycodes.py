"""Physical-key lookup for keyboard teaching: X11 keycode -> the key's US-layout character.

Tk reports the layout/IME/Shift-dependent keysym ("I", Hangul jamo, ...) but the hardware keycode does not change,
so shortcuts resolve through the keycode and work in Korean input mode and with Caps Lock / Shift.
"""

import ctypes
import ctypes.util
import os

# Standard evdev keycodes (X11 keycode = evdev + 8) of a PC keyboard, used when X11 cannot be queried.
_EVDEV_FALLBACK = {
    "1": 10, "2": 11, "3": 12, "4": 13, "5": 14, "6": 15, "7": 16, "8": 17, "9": 18, "0": 19,
    "q": 24, "w": 25, "e": 26, "r": 27, "t": 28, "y": 29, "u": 30, "i": 31, "o": 32, "p": 33,
    "a": 38, "s": 39, "d": 40, "f": 41, "g": 42, "h": 43, "j": 44, "k": 45, "l": 46,
    "z": 52, "x": 53, "c": 54, "v": 55, "b": 56, "n": 57, "m": 58,
}


def physical_keycodes(chars):
    """{keycode: char} for the given lowercase letters / digits."""
    chars = [c for c in chars if c in _EVDEV_FALLBACK]
    try:
        x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_uint
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        name = os.environ.get("DISPLAY")
        display = x11.XOpenDisplay(name.encode() if name else None)
        if not display:
            raise OSError("no X11 display")
        try:
            found = {int(x11.XKeysymToKeycode(display, ord(c))): c for c in chars}
        finally:
            x11.XCloseDisplay(display)
        found.pop(0, None)
        if len(found) == len(chars):
            return found
    except OSError:
        pass
    return {_EVDEV_FALLBACK[c]: c for c in chars}


def bypass_input_method():
    """Call before tk.Tk(): the GUI takes raw keys, not the X input method's.

    With ibus (XMODIFIERS=@im=ibus) in Korean mode, ibus-hangul filters the key events and Tk never sees the press
    (the keycode routing above cannot help). Teaching shortcuts must work in any input mode, and the GUI's fields take
    numbers / paths only, so this process opens no input method; other applications keep theirs.
    """
    os.environ["XMODIFIERS"] = "@im=none"


def disable_tk_input_method(root):
    """After tk.Tk(): Tk's own XIM filtering off as well (a no-op where Tk has no XIM support)."""
    try:
        root.tk.call("tk", "useinputmethods", "0")
    except Exception:        # noqa: BLE001 - a Tk build without the option keeps its default
        pass
