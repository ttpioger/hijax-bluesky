"""A desktop window that shows pictures, with pygame-ce (extra ``window``)."""

import os

from . import need, scene


def load_pygame():
    """Import pygame-ce, or give an error that names the extra."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    return need("pygame")


class Window:
    """Shows pictures, ``PICTURES_PER_SECOND`` at most. pygame has one window per program."""

    def __init__(self, size, title):
        self.pygame, self.size, self.title, self.clock, self.shown = load_pygame(), size, title, None, 0

    def show(self, picture):
        """Show an array ``[height, width, 3]``. The first picture opens the window."""
        pygame = self.pygame
        if self.clock is None or pygame.display.get_surface() is None:
            try:
                pygame.display.init()
                pygame.display.set_mode(self.size)
            except pygame.error as error:
                raise RuntimeError(f"No window could be opened ({error}). On a computer without a screen use "
                                   'render_mode="rgb_array" or hijax_bluesky.render.Recorder.') from error
            pygame.display.set_caption(self.title)
            self.clock = pygame.time.Clock()
        surface = pygame.image.frombuffer(picture.tobytes(), self.size, "RGB")
        pygame.display.get_surface().blit(surface, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(scene.PICTURES_PER_SECOND)
        self.shown += 1

    def close(self):
        """Close the window. A second call does nothing."""
        if self.clock is not None:
            self.pygame.display.quit()
            self.clock = None
