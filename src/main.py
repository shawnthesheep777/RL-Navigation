import pygame

pygame.init()
ROWS, COLS = 20, 20
CELL = 32
W, H = COLS * CELL, ROWS * CELL

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 39, 42)

screen = pygame.display.set_mode((W, H))
clock = pygame.time.Clock()

grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]

grid[3][5] = 1
grid[10][2] = 1

def draw(surface):
    surface.fill(WHITE)

    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] == 1:
                rect = pygame.Rect(c * CELL, r * CELL, CELL, CELL)
                pygame.draw.rect(surface, RED, rect)

    for x in range(0, W + 1, CELL):
        pygame.draw.line(surface, BLACK, (x, 0), (x, H), 1)

    for y in range(0, H + 1, CELL):
        pygame.draw.line(surface, BLACK, (0, y), (W, y), 1)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    draw(screen)
    pygame.display.flip()
    clock.tick(60) # FPS

pygame.quit()
