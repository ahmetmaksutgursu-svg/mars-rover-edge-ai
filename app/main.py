import sys
import tkinter as tk

from . import config
from .gui import MarsRoverApp

TABAN_GENISLIK = 1400
TABAN_YUKSEKLIK = 850


def _dpi_farkindaligini_ac() -> float:
    if sys.platform != "win32":
        return 1.0

    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            return 1.0

    try:
        dc = ctypes.windll.user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(dc, 88)
        ctypes.windll.user32.ReleaseDC(0, dc)
        return (dpi / 96.0) if dpi else 1.0
    except Exception:
        return 1.0


def run():
    olcek = _dpi_farkindaligini_ac()

    root = tk.Tk()
    if olcek > 1.01:
        root.tk.call("tk", "scaling", olcek * 96.0 / 72.0)

    if olcek > 1.01:
        config.LOG_IMAGE_MAX_PX = int(config.LOG_IMAGE_MAX_PX * olcek)
        config.PIXEL_VIEW_MAX_PX = int(config.PIXEL_VIEW_MAX_PX * olcek)

    MarsRoverApp(root)

    if olcek > 1.01:
        gen = min(int(TABAN_GENISLIK * olcek), root.winfo_screenwidth() - 40)
        yuk = min(int(TABAN_YUKSEKLIK * olcek), root.winfo_screenheight() - 80)
        root.geometry("%dx%d" % (gen, yuk))

    root.mainloop()


if __name__ == "__main__":
    run()
