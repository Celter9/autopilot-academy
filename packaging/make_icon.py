"""Draw the app icon (a road seen from the car, with a fan of LiDAR rays) in the app's
Cobalt & Ember colours. Writes autopilot/assets/icon.png (the window icon) and
packaging/icon.ico (the .exe and installer icon).

    python packaging/make_icon.py      (needs pygame and Pillow)
"""
import os
from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame                    # noqa: E402
from PIL import Image            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COBALT, EMBER, WHITE, INK = (46, 91, 255), (242, 104, 60), (255, 255, 255), (20, 24, 31)
S = 1024   # draw big, then shrink: smooth edges


def draw():
    pygame.init()
    surf = pygame.Surface((S, S), pygame.SRCALPHA)
    pygame.draw.rect(surf, COBALT, (40, 40, S - 80, S - 80), border_radius=220)
    horizon, cx = 390, S // 2
    # Road: a trapezoid narrowing to the horizon, with a dashed centre line
    road = [(cx - 70, horizon), (cx + 70, horizon), (cx + 400, S - 120), (cx - 400, S - 120)]
    pygame.draw.polygon(surf, (30, 64, 200), road)
    for edge in ((road[0], road[3]), (road[1], road[2])):
        pygame.draw.line(surf, WHITE, *edge, 26)
    for t0, t1 in ((0.08, 0.2), (0.32, 0.5), (0.64, 0.9)):
        y0, y1 = horizon + t0 * (S - 120 - horizon), horizon + t1 * (S - 120 - horizon)
        w0, w1 = 6 + 20 * t0, 6 + 20 * t1
        pygame.draw.polygon(surf, WHITE, [(cx - w0, y0), (cx + w0, y0), (cx + w1, y1), (cx - w1, y1)])
    # LiDAR rays fanning out from the car, hits marked in ember
    car = (cx, S - 210)
    for end in ((cx - 330, 470), (cx - 190, 330), (cx, 250), (cx + 190, 330), (cx + 330, 470)):
        pygame.draw.line(surf, (255, 255, 255, 150), car, end, 12)
        pygame.draw.circle(surf, EMBER, end, 34)
    pygame.draw.rect(surf, EMBER, (cx - 70, S - 250, 140, 90), border_radius=24)
    pygame.draw.rect(surf, INK, (cx - 46, S - 236, 92, 26), border_radius=8)
    return surf


def main():
    surf = draw()
    data = pygame.image.tobytes(surf, "RGBA")
    img = Image.frombytes("RGBA", (S, S), data)
    assets = ROOT / "autopilot" / "assets"
    assets.mkdir(exist_ok=True)
    img.resize((256, 256), Image.LANCZOS).save(assets / "icon.png")
    img.resize((256, 256), Image.LANCZOS).save(ROOT / "packaging" / "icon.ico",
                                               sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", assets / "icon.png", "and", ROOT / "packaging" / "icon.ico")


if __name__ == "__main__":
    main()
