"""Gaze Breakout — the bundled demo game for the eye tracker.

Deliberately knows nothing about gaze: the paddle follows the OS mouse cursor
(which `gaze mouse` moves with your eyes) or the arrow keys (which `gaze keys`
presses). If it plays with a mouse, it plays with your eyes — same input path
any off-the-shelf game uses.

Tuned to be gaze-friendly: wide paddle, moderate ball speed, generous lives.
Keys: R restart, ESC quit.
"""

import random
import sys

import pygame

W, H = 960, 720
PADDLE_W, PADDLE_H = 220, 16
BALL_R = 9
BALL_SPEED0 = 5.2
SPEEDUP = 1.03          # per paddle hit
KEY_PADDLE_SPEED = 11
BRICK_ROWS, BRICK_COLS = 5, 10
LIVES = 5

BG = (18, 18, 24)
FG = (230, 230, 235)
PADDLE_C = (0, 200, 255)
BALL_C = (255, 210, 60)
ROW_COLORS = [(226, 61, 91), (235, 129, 46), (240, 200, 50), (110, 200, 80), (70, 160, 240)]


def _new_ball():
    ang = random.uniform(-0.6, 0.6)
    return {
        "x": W / 2, "y": H * 0.62,
        "vx": BALL_SPEED0 * ang, "vy": -BALL_SPEED0,
    }


def _new_bricks():
    bw, bh, gap, top = W // BRICK_COLS, 26, 4, 70
    bricks = []
    for r in range(BRICK_ROWS):
        for c in range(BRICK_COLS):
            bricks.append(
                (pygame.Rect(c * bw + gap // 2, top + r * (bh + gap), bw - gap, bh),
                 ROW_COLORS[r % len(ROW_COLORS)])
            )
    return bricks


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Gaze Breakout")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 30)
    big = pygame.font.SysFont(None, 64)

    paddle_x = W / 2
    ball = _new_ball()
    bricks = _new_bricks()
    score, lives = 0, LIVES
    state = "play"  # play / dead / won / lost

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit()
                return 0
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return 0
                if ev.key == pygame.K_r:
                    ball, bricks = _new_ball(), _new_bricks()
                    score, lives, state = 0, LIVES, "play"
                if ev.key == pygame.K_SPACE and state == "dead":
                    ball, state = _new_ball(), "play"
            if ev.type == pygame.MOUSEMOTION:
                # follow the mouse only when it actually moves, so releasing an arrow
                # key (gaze back to center) leaves the paddle where it is
                paddle_x = ev.pos[0]
            if ev.type == pygame.MOUSEBUTTONDOWN and state == "dead":
                # a dwell/blink click serves the next ball
                ball, state = _new_ball(), "play"

        # Paddle input: arrow keys (what `gaze keys` presses) move it; mouse motion
        # (handled above) moves it too. Both are the same inputs any game sees.
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            paddle_x -= KEY_PADDLE_SPEED
        elif keys[pygame.K_RIGHT]:
            paddle_x += KEY_PADDLE_SPEED
        paddle_x = max(PADDLE_W / 2, min(W - PADDLE_W / 2, paddle_x))
        paddle = pygame.Rect(int(paddle_x - PADDLE_W / 2), H - 48, PADDLE_W, PADDLE_H)

        if state == "play":
            ball["x"] += ball["vx"]
            ball["y"] += ball["vy"]
            if ball["x"] < BALL_R or ball["x"] > W - BALL_R:
                ball["vx"] *= -1
                ball["x"] = max(BALL_R, min(W - BALL_R, ball["x"]))
            if ball["y"] < BALL_R:
                ball["vy"] *= -1
                ball["y"] = BALL_R

            brect = pygame.Rect(int(ball["x"] - BALL_R), int(ball["y"] - BALL_R),
                                BALL_R * 2, BALL_R * 2)
            if brect.colliderect(paddle) and ball["vy"] > 0:
                # Reflect with english: hit position steers the ball
                rel = (ball["x"] - paddle_x) / (PADDLE_W / 2)
                speed = (ball["vx"] ** 2 + ball["vy"] ** 2) ** 0.5 * SPEEDUP
                ball["vx"] = speed * 0.75 * rel
                ball["vy"] = -abs((speed**2 - ball["vx"] ** 2) ** 0.5)

            hit_i = brect.collidelist([b[0] for b in bricks])
            if hit_i >= 0:
                rect, _ = bricks.pop(hit_i)
                score += 10
                # Reflect off the nearest brick face
                if abs(ball["x"] - rect.centerx) / rect.w > abs(ball["y"] - rect.centery) / rect.h:
                    ball["vx"] *= -1
                else:
                    ball["vy"] *= -1
                if not bricks:
                    state = "won"

            if ball["y"] > H + BALL_R:
                lives -= 1
                state = "lost" if lives <= 0 else "dead"

        screen.fill(BG)
        for rect, color in bricks:
            pygame.draw.rect(screen, color, rect, border_radius=4)
        pygame.draw.rect(screen, PADDLE_C, paddle, border_radius=8)
        if state in ("play", "dead"):
            pygame.draw.circle(screen, BALL_C, (int(ball["x"]), int(ball["y"])), BALL_R)
        screen.blit(font.render(f"score {score}   lives {lives}", True, FG), (16, 12))
        if state == "dead":
            screen.blit(big.render("Click (dwell) or SPACE to serve", True, FG), (W // 2 - 320, H // 2))
        elif state == "won":
            screen.blit(big.render("You won! R to restart", True, FG), (W // 2 - 240, H // 2))
        elif state == "lost":
            screen.blit(big.render("Game over — R to restart", True, FG), (W // 2 - 260, H // 2))
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    sys.exit(main())
