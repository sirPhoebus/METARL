from __future__ import annotations
from typing import Optional

import pygame


class GridworldPygameRenderer:
    def __init__(self, width_cells: int, height_cells: int | None = None, *, cell: int = 64, margin: int = 16, fps: float = 8.0):
        pygame.init()
        pygame.font.init()
        if height_cells is None:
            height_cells = width_cells
        self.cols = int(max(1, width_cells))
        self.rows = int(max(1, height_cells))
        self.cell = max(1, int(cell))
        self.margin = margin
        # Determine a safe window size and introduce a viewport
        try:
            dinfo = pygame.display.Info()
            # Leave space for OS decorations; keep panel visible
            max_w = max(800, int(dinfo.current_w * 0.9))
            max_h = max(600, int(dinfo.current_h * 0.9))
        except Exception:
            max_w, max_h = 1280, 800
        self.panel_width = max(600, int(self.cell * 10))
        # Compute how many cells we can show given max window dimensions
        max_play_w = max(400, max_w - self.panel_width)
        max_play_h = max(300, max_h)
        # If grid fits, show full; otherwise cap and scroll via camera
        full_play_w = self.cols * self.cell + margin * 2
        full_play_h = self.rows * self.cell + margin * 2
        self.play_width = min(full_play_w, max_play_w)
        self.play_height = min(full_play_h, max_play_h)
        # Visible cells within viewport
        self.view_cols = max(1, (self.play_width - margin * 2) // self.cell)
        self.view_rows = max(1, (self.play_height - margin * 2) // self.cell)
        # Hard cap the number of visible cells for performance
        max_view_cols = min(self.cols, 160)
        max_view_rows = min(self.rows, 120)
        self.view_cols = min(self.view_cols, max_view_cols)
        self.view_rows = min(self.view_rows, max_view_rows)
        # Recompute play area to match capped viewport
        self.play_width = self.view_cols * self.cell + margin * 2
        self.play_height = self.view_rows * self.cell + margin * 2
        # Recompute surface dims accordingly
        self.surface_w = self.play_width + self.panel_width
        self.surface_h = max(self.play_height, margin * 2 + 260)
        # Camera (top-left cell of viewport)
        self.cam_x = 0
        self.cam_y = 0
        # Surface dimensions
        self.surface_w = self.play_width + self.panel_width
        self.surface_h = max(self.play_height, margin * 2 + 260)
        # Maintain old attribute names for compatibility
        self.width = self.surface_w
        self.height = self.surface_h
        self.grid = max(self.cols, self.rows)
        try:
            self.screen = pygame.display.set_mode((self.surface_w, self.surface_h), pygame.SCALED | pygame.DOUBLEBUF)
        except Exception:
            self.screen = pygame.display.set_mode((self.surface_w, self.surface_h))
        pygame.display.set_caption("Gridworld Skill Chaining")
        self.clock = pygame.time.Clock()
        self.fps = fps
        self.font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 16)
        self.tile_font = pygame.font.SysFont("consolas", max(12, int(self.cell * 0.6)))
        self.paused = False
        self._action_log_offset = 0
        self._log_lines: list[str] = []
        self.follow_agent = True
        self._beam_tile: Optional[pygame.Surface] = None
        # Fog/cache state
        self._fog_tile: Optional[pygame.Surface] = None
        self._fog_surface: Optional[pygame.Surface] = None
        self._fog_prev_view: Optional[tuple[int, int, int, int]] = None
        self._fog_known_view: set[tuple[int, int]] = set()
        self._fog_last_known_count: int = -1
        self._grid_bg: Optional[pygame.Surface] = None
        # HUD throttling
        self._hud_tick = 0
        self.hud_throttle = 2
        self.fog_throttle = 1
        self._caption_counter = 0
        # Static walls layer cache
        self._walls_layer: Optional[pygame.Surface] = None
        self._walls_sig: Optional[frozenset] = None
        self._walls_view: Optional[tuple[int,int,int,int]] = None
        # Whole-world static layers (caches pan cheaply)
        self._world_walls: Optional[pygame.Surface] = None
        self._world_walls_sig: Optional[frozenset] = None
        self._world_blocks: Optional[pygame.Surface] = None
        self._world_blocks_sig: Optional[frozenset] = None
        # Static blocks layer cache
        self._blocks_layer: Optional[pygame.Surface] = None
        self._blocks_sig: Optional[frozenset] = None
        self._blocks_view: Optional[tuple[int,int,int,int]] = None
        # Minimal render mode
        self.minimal_render = False

        # Colors
        self.bg = (245, 245, 245)
        self.grid_line = (210, 210, 210)
        self.agent_c = (66, 135, 245)
        self.goal_c = (77, 201, 112)
        self.at_goal_c = (255, 200, 0)
        self.text_c = (30, 30, 30)
        self.plan_c = (120, 120, 255)
        self.reason_c = (255, 120, 120)
        self.bar_bg = (230, 230, 230)
        self.key_c = (240, 200, 60)
        self.door_c = (160, 110, 60)
        self.key_palette = [
            (220, 70, 70),   # red
            (70, 200, 100),  # green
            (80, 120, 240),  # blue
            (240, 200, 60),  # yellow
        ]
        self.key_names = ["Red", "Green", "Blue", "Yellow"]
        self.wall_c = (80, 80, 80)
        self.hazard_c = (220, 60, 60)
        self.free_c = (230, 242, 255)
        self.black = (0, 0, 0)

    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                if event.key == pygame.K_f:
                    # Toggle follow camera
                    self.follow_agent = not self.follow_agent
                if event.key == pygame.K_PAGEUP:
                    self._action_log_offset = max(0, self._action_log_offset - 3)
                if event.key == pygame.K_PAGEDOWN:
                    max_off = max(0, len(self._log_lines) - 6)
                    self._action_log_offset = min(max_off, self._action_log_offset + 3)
                # Manual camera panning
                if event.key == pygame.K_LEFT:
                    self.cam_x = max(0, self.cam_x - max(1, self.view_cols // 8))
                if event.key == pygame.K_RIGHT:
                    self.cam_x = min(max(0, self.cols - self.view_cols), self.cam_x + max(1, self.view_cols // 8))
                if event.key == pygame.K_UP:
                    self.cam_y = max(0, self.cam_y - max(1, self.view_rows // 8))
                if event.key == pygame.K_DOWN:
                    self.cam_y = min(max(0, self.rows - self.view_rows), self.cam_y + max(1, self.view_rows // 8))
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 4:  # scroll up
                    self._action_log_offset = max(0, self._action_log_offset - 1)
                elif event.button == 5:  # scroll down
                    max_off = max(0, len(self._log_lines) - 6)
                    self._action_log_offset = min(max_off, self._action_log_offset + 1)
        return True

    def wait_if_paused(self) -> bool:
        """Block render loop while paused, processing events. Return False if quit."""
        while self.paused:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return False
                    if event.key == pygame.K_SPACE:
                        self.paused = False
            # Draw a translucent overlay with "Paused"
            overlay = pygame.Surface((self.surface_w, self.surface_h), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 120))
            self.screen.blit(overlay, (0, 0))
            text = self.font.render("Paused - press SPACE to resume", True, (255, 255, 255))
            rect = text.get_rect(center=(self.surface_w // 2, self.surface_h // 2))
            self.screen.blit(text, rect)
            pygame.display.flip()
            self.clock.tick(30)
        return True

    def _update_beam_tile(self):
        # Cache semi-transparent tile for beams
        size = max(1, self.cell - 2)
        if self._beam_tile is None or self._beam_tile.get_width() != size:
            s = pygame.Surface((size, size), pygame.SRCALPHA)
            s.fill((255, 80, 80, 100))
            try:
                self._beam_tile = s.convert_alpha()
            except Exception:
                self._beam_tile = s

    def _update_fog_tile(self):
        # Cache semi-transparent tile for fog cells
        size = max(1, self.cell - 2)
        if self._fog_tile is None or self._fog_tile.get_width() != size:
            s = pygame.Surface((size, size), pygame.SRCALPHA)
            s.fill((0, 0, 0, 80))
            try:
                self._fog_tile = s.convert_alpha()
            except Exception:
                self._fog_tile = s

    def _ensure_grid_bg(self):
        # Pre-render static gridlines to a surface for reuse
        need_new = (
            self._grid_bg is None or
            self._grid_bg.get_width() != self.play_width or
            self._grid_bg.get_height() != self.play_height
        )
        if need_new:
            surf = pygame.Surface((self.play_width, self.play_height), pygame.SRCALPHA)
            surf.fill(self.bg)
            # Grid lines within viewport area
            for i in range(self.view_cols + 1):
                x = self.margin + i * self.cell
                y0 = self.margin
                y1 = self.margin + self.view_rows * self.cell
                pygame.draw.line(surf, self.grid_line, (x, y0), (x, y1), 1)
            for j in range(self.view_rows + 1):
                y = self.margin + j * self.cell
                x0 = self.margin
                x1 = self.margin + self.view_cols * self.cell
                pygame.draw.line(surf, self.grid_line, (x0, y), (x1, y), 1)
            try:
                self._grid_bg = surf.convert_alpha()
            except Exception:
                self._grid_bg = surf

    def _center_camera_on(self, gx: int, gy: int):
        if not self.follow_agent:
            return
        # Keep agent roughly centered, clamped to map bounds
        target_x = max(0, min(gx - self.view_cols // 2, self.cols - self.view_cols))
        target_y = max(0, min(gy - self.view_rows // 2, self.rows - self.view_rows))
        self.cam_x = int(target_x)
        self.cam_y = int(target_y)

    def get_viewport(self) -> tuple[int, int, int, int]:
        """Return (x, y, w, h) of the current viewport in grid cells."""
        return self.cam_x, self.cam_y, self.view_cols, self.view_rows

    def _grid_to_screen(self, gx: int, gy: int) -> tuple[int, int]:
        # Convert grid coords to pixel coords within the viewport
        sx = self.margin + (gx - self.cam_x) * self.cell
        sy = self.margin + (gy - self.cam_y) * self.cell
        return sx, sy

    def draw_grid(self):
        # Background: blit cached grid lines surface and draw side panel
        self._ensure_grid_bg()
        self.screen.blit(self._grid_bg, (0, 0))
        # Side panel background
        panel_rect = pygame.Rect(self.play_width, 0, self.panel_width, self.surface_h)
        pygame.draw.rect(self.screen, (238, 238, 238), panel_rect)
        pygame.draw.line(self.screen, (200, 200, 200), (self.play_width, 0), (self.play_width, self.surface_h), 1)

    def draw_agent_goal(self, ax: int, ay: int, gx: int, gy: int, kx: int | None = None, ky: int | None = None, has_key: bool = False, door_known: bool = True):
        # Convert grid to pixels: top-left origin, y downward
        axp = self._grid_to_screen(ax, ay)[0] + self.cell // 2
        ayp = self._grid_to_screen(ax, ay)[1] + self.cell // 2
        gxp = self._grid_to_screen(gx, gy)[0] + self.cell // 2
        gyp = self._grid_to_screen(gx, gy)[1] + self.cell // 2

        if ax == gx and ay == gy:
            # Draw a star-like circle for success
            r = self.cell // 3
            pygame.draw.circle(self.screen, self.at_goal_c, (axp, ayp), r)
            pygame.draw.circle(self.screen, (255, 170, 0), (axp, ayp), r, 3)
        else:
            # Draw door if known
            if door_known:
                if getattr(self, 'minimal_render', False):
                    pygame.draw.rect(self.screen, self.door_c, (gxp - self.cell // 3, gyp - self.cell // 3, (2 * self.cell) // 3, (2 * self.cell) // 3))
                else:
                    dsurf = self.tile_font.render("D", True, self.black)
                    drect = dsurf.get_rect(center=(gxp, gyp))
                    self.screen.blit(dsurf, drect)
            # Draw key if not collected near agent marker
            if kx is not None and ky is not None and not has_key:
                kxp = self._grid_to_screen(kx, ky)[0] + self.cell // 2
                kyp = self._grid_to_screen(kx, ky)[1] + self.cell // 2
                ksurf = self.tile_font.render("K", True, self.black)
                krect = ksurf.get_rect(center=(kxp, kyp))
                self.screen.blit(ksurf, krect)
            # Agent
            if getattr(self, 'minimal_render', False):
                pygame.draw.circle(self.screen, (20, 20, 200), (axp, ayp), max(2, self.cell // 3))
            else:
                asurf = self.tile_font.render("A", True, (20, 20, 200))
                arect = asurf.get_rect(center=(axp, ayp))
                self.screen.blit(asurf, arect)

    def draw_hud(self, t: int, skill: str, action: str, reward: float, total_reward: float, comm_symbols: str = "", comm_seq: str = "", token_probs: list[tuple[str, float]] | None = None, status_text: str | None = None, measured_fps: float | None = None) -> int:
        panel_x = self.play_width + self.margin
        panel_w = self.panel_width - self.margin * 2
        cursor_y = self.margin
        # Legend for key colors
        legend = " ".join([f"{i}={self.key_names[i % len(self.key_names)]}" for i in range(len(self.key_names))])
        lines = [
            f"t={t}  skill={skill}  action={action}",
            f"reward={reward:.2f}  total={total_reward:.2f}",
            (f"fps={measured_fps:.1f}/{self.fps:.0f}" if measured_fps is not None and measured_fps > 0 else f"fps=-/{self.fps:.0f}"),
            ("comm symbols: " + comm_symbols) if comm_symbols else "comm symbols: -",
            ("comm seq: " + comm_seq) if comm_seq else "comm seq: -",
            ("key colors: " + legend),
            "ESC quit  |  SPACE pause/resume",
        ]
        for i, text in enumerate(lines):
            surf = self.font.render(text, True, self.text_c)
            self.screen.blit(surf, (panel_x, cursor_y))
            cursor_y += 22
        # Token probabilities (top-k)
        if token_probs:
            self.screen.blit(self.font.render("top-k tokens:", True, self.text_c), (panel_x, cursor_y))
            cursor_y += 22
            for tok, p in token_probs[:6]:
                text = f"{tok}: {p:.2f}"
                surf = self.small_font.render(text, True, self.text_c)
                self.screen.blit(surf, (panel_x, cursor_y))
                cursor_y += self.small_font.get_linesize()
        # Keys collected summary (right column bottom)
        status_y = cursor_y + 6
        if hasattr(self, '_keys_collected_state'):
            kc, kt = self._keys_collected_state
            x = panel_x
            msg = f"keys: {kc}/{kt}" if (kc is not None and kt is not None) else "keys: -"
            self.screen.blit(self.font.render(msg, True, self.text_c), (x, status_y))
        cursor_y = status_y + self.font.get_linesize() + 6
        # Status footer
        if status_text:
            footer = self.small_font.render(status_text, True, self.text_c)
            self.screen.blit(footer, (panel_x, cursor_y))
            cursor_y += self.small_font.get_linesize() + 6
        return cursor_y

    def draw_free(self, free: list[tuple[int, int]] | None):
        # Optional aesthetic; skip if too many to draw
        if not free:
            return
        if getattr(self, 'minimal_render', False):
            return
        if len(free) > (self.view_cols * self.view_rows * 2):
            return
        vx, vy, vw, vh = self.get_viewport()
        for (fx, fy) in free:
            if not (vx <= fx < vx + vw and vy <= fy < vy + vh):
                continue
            x, y = self._grid_to_screen(fx, fy)
            pygame.draw.rect(self.screen, self.free_c, (x + 1, y + 1, self.cell - 2, self.cell - 2))

    def draw_walls_hazards_keys(self, walls: list[tuple[int, int]] | None, hazards: list[tuple[int, int]] | None, keys: list[tuple[int, int]] | None, collected: list[bool] | None):
        # Draw walls via world layer cache (pan with src rect)
        if walls:
            self._blit_world_walls(walls)
        # Hazards as black 'M' symbols (monsters)
        if hazards:
            vx, vy, vw, vh = self.get_viewport()
            for (hx, hy) in hazards:
                if not (vx <= hx < vx + vw and vy <= hy < vy + vh):
                    continue
                if getattr(self, 'minimal_render', False):
                    x, y = self._grid_to_screen(hx, hy)
                    pygame.draw.rect(self.screen, (200, 50, 50), (x + 2, y + 2, self.cell - 4, self.cell - 4))
                else:
                    cx = self._grid_to_screen(hx, hy)[0] + self.cell // 2
                    cy = self._grid_to_screen(hx, hy)[1] + self.cell // 2
                    surf = self.tile_font.render("M", True, self.black)
                    rect = surf.get_rect(center=(cx, cy))
                    self.screen.blit(surf, rect)

    def draw_turrets(self, turrets: list[tuple[int, int]] | None):
        if not turrets:
            return
        vx, vy, vw, vh = self.get_viewport()
        for (tx, ty) in turrets:
            if not (vx <= tx < vx + vw and vy <= ty < vy + vh):
                continue
            if getattr(self, 'minimal_render', False):
                x, y = self._grid_to_screen(tx, ty)
                pygame.draw.rect(self.screen, (200, 60, 20), (x + 2, y + 2, self.cell - 4, self.cell - 4))
            else:
                cx = self._grid_to_screen(tx, ty)[0] + self.cell // 2
                cy = self._grid_to_screen(tx, ty)[1] + self.cell // 2
                surf = self.tile_font.render("T", True, (200, 60, 20))
                rect = surf.get_rect(center=(cx, cy))
                self.screen.blit(surf, rect)

    def draw_beams(self, beams: list[tuple[int, int]] | None):
        if not beams:
            return
        self._update_beam_tile()
        vx, vy, vw, vh = self.get_viewport()
        for (bx, by) in beams:
            if not (vx <= bx < vx + vw and vy <= by < vy + vh):
                continue
            x, y = self._grid_to_screen(bx, by)
            self.screen.blit(self._beam_tile, (x + 1, y + 1))

    def draw_blocks(self, blocks: list[tuple[int, int]] | None):
        if not blocks:
            return
        self._blit_blocks_layer(blocks)

    def draw_keys(self, keys: list[tuple[int, int]] | None, collected: list[bool] | None):
        # Keys as black 'K' symbols; accept None placeholders to keep indices aligned
        if keys is None or collected is None:
            return
        vx, vy, vw, vh = self.get_viewport()
        for idx, kpos in enumerate(keys):
            if kpos is None:
                continue
            if idx >= len(collected) or collected[idx]:
                continue
            kx, ky = kpos
            if not (vx <= kx < vx + vw and vy <= ky < vy + vh):
                continue
            if getattr(self, 'minimal_render', False):
                x, y = self._grid_to_screen(kx, ky)
                color = self.key_palette[idx % len(self.key_palette)]
                pygame.draw.circle(self.screen, color, (x + self.cell // 2, y + self.cell // 2), max(2, self.cell // 4))
            else:
                cx = self._grid_to_screen(kx, ky)[0] + self.cell // 2
                cy = self._grid_to_screen(kx, ky)[1] + self.cell // 2
                # Color-code key symbol by palette index
                color = self.key_palette[idx % len(self.key_palette)]
                surf = self.tile_font.render("K", True, color)
                rect = surf.get_rect(center=(cx, cy))
                self.screen.blit(surf, rect)

    def _ensure_world_walls(self, walls: list[tuple[int,int]]):
        sig = frozenset(walls)
        need_new = (self._world_walls is None or self._world_walls_sig != sig)
        if need_new:
            ow = self.cols * self.cell
            oh = self.rows * self.cell
            surf = pygame.Surface((ow, oh), pygame.SRCALPHA)
            # Draw each wall tile once onto world surface
            for (wx, wy) in sig:
                rx = wx * self.cell + 1
                ry = wy * self.cell + 1
                pygame.draw.rect(surf, self.wall_c, (rx, ry, self.cell - 2, self.cell - 2))
            try:
                self._world_walls = surf.convert_alpha()
            except Exception:
                self._world_walls = surf
            self._world_walls_sig = sig

    def _blit_world_walls(self, walls: list[tuple[int,int]]):
        self._ensure_world_walls(walls)
        if self._world_walls is None:
            return
        vx, vy, vw, vh = self.get_viewport()
        src_rect = pygame.Rect(vx * self.cell, vy * self.cell, vw * self.cell, vh * self.cell)
        self.screen.blit(self._world_walls, (self.margin, self.margin), area=src_rect)

    def _ensure_world_blocks(self, blocks: list[tuple[int,int]]):
        sig = frozenset(blocks)
        need_new = (self._world_blocks is None or self._world_blocks_sig != sig)
        if need_new:
            ow = self.cols * self.cell
            oh = self.rows * self.cell
            surf = pygame.Surface((ow, oh), pygame.SRCALPHA)
            for (bx, by) in sig:
                rx = bx * self.cell + 3
                ry = by * self.cell + 3
                pygame.draw.rect(surf, (110, 85, 60), (rx, ry, self.cell - 6, self.cell - 6))
            try:
                self._world_blocks = surf.convert_alpha()
            except Exception:
                self._world_blocks = surf
            self._world_blocks_sig = sig

    def _blit_blocks_layer(self, blocks: list[tuple[int,int]]):
        self._ensure_world_blocks(blocks)
        if self._world_blocks is None:
            return
        vx, vy, vw, vh = self.get_viewport()
        src_rect = pygame.Rect(vx * self.cell, vy * self.cell, vw * self.cell, vh * self.cell)
        self.screen.blit(self._world_blocks, (self.margin, self.margin), area=src_rect)

    def overlay_unknown(self, known: set[tuple[int, int]] | None):
        if known is None:
            return
        if getattr(self, 'minimal_render', False):
            return
        vx, vy, vw, vh = self.get_viewport()
        view = (vx, vy, vw, vh)
        # If nothing changed in knowledge and view stayed same, reuse existing fog without scanning
        try:
            total_known = len(known)
        except Exception:
            total_known = -1
        ft = max(1, int(getattr(self, 'fog_throttle', 1)))
        # Skip heavy fog updates on non-fog-throttle frames if we have a prior surface
        if (
            self._fog_surface is not None and
            self._fog_prev_view == view and
            (self._fog_last_known_count == total_known or (self._hud_tick % ft) != 0)
        ):
            self.screen.blit(self._fog_surface, (self.margin, self.margin))
            return
        # Ensure fog surface sized to viewport grid area
        want_w = vw * self.cell
        want_h = vh * self.cell
        need_new = (
            self._fog_surface is None or
            self._fog_surface.get_width() != want_w or
            self._fog_surface.get_height() != want_h or
            self._fog_prev_view is None or
            (self._fog_prev_view[0] != vx or self._fog_prev_view[1] != vy or self._fog_prev_view[2] != vw or self._fog_prev_view[3] != vh)
        )
        if need_new:
            # Rebuild fog for new viewport
            s = pygame.Surface((want_w, want_h), pygame.SRCALPHA)
            try:
                self._fog_surface = s.convert_alpha()
            except Exception:
                self._fog_surface = s
            self._fog_surface.fill((0, 0, 0, 80))
            # Clear known cells
            for yy in range(vy, vy + vh):
                for xx in range(vx, vx + vw):
                    if (xx, yy) in known:
                        rx = (xx - vx) * self.cell + 1
                        ry = (yy - vy) * self.cell + 1
                        self._fog_surface.fill((0, 0, 0, 0), pygame.Rect(rx, ry, self.cell - 2, self.cell - 2))
            # Track known cells in current view
            self._fog_known_view = {(xx, yy) for yy in range(vy, vy + vh) for xx in range(vx, vx + vw) if (xx, yy) in known}
            self._fog_prev_view = view
            self._fog_last_known_count = total_known
        else:
            # Delta clear: only clear newly known cells in current viewport
            cur_known_view = {(xx, yy) for yy in range(vy, vy + vh) for xx in range(vx, vx + vw) if (xx, yy) in known}
            new_known = cur_known_view - self._fog_known_view
            if new_known:
                for (xx, yy) in new_known:
                    rx = (xx - vx) * self.cell + 1
                    ry = (yy - vy) * self.cell + 1
                    self._fog_surface.fill((0, 0, 0, 0), pygame.Rect(rx, ry, self.cell - 2, self.cell - 2))
                self._fog_known_view |= new_known
            self._fog_last_known_count = total_known
        # Blit fog surface over play area
        self.screen.blit(self._fog_surface, (self.margin, self.margin))

    def draw_bar_graph(self, values: list[float], x: int, y: int, w: int, h: int, color: tuple[int, int, int], label: str):
        # Background
        pygame.draw.rect(self.screen, self.bar_bg, (x, y, w, h))
        # Clamp and subset to first N bars for readability
        N = min(24, len(values)) if values else 0
        if N <= 0:
            return
        sub = values[:N]
        # Scale bars by max abs
        m = max(1e-6, max(abs(v) for v in sub))
        bar_w = max(1, int(w / N))
        for i, v in enumerate(sub):
            frac = abs(v) / m
            bh = int(frac * (h - 20))
            bx = x + i * bar_w
            by = y + (h - 20) - bh
            pygame.draw.rect(self.screen, color, (bx, by, bar_w - 1, bh))
        # Label
        surf = self.small_font.render(label, True, self.text_c)
        self.screen.blit(surf, (x + 4, y + h - 18))

    def draw_log(self, lines: list[str], x: int, y: int, w: int, h: int, offset: int = 0, visible: int = 8):
        pygame.draw.rect(self.screen, self.bar_bg, (x, y, w, h))
        total = len(lines)
        if visible <= 0:
            return
        start = max(0, total - visible - offset)
        end = start + visible
        subset = lines[start:end]
        yy = y + 6
        for line in subset:
            surf = self.small_font.render(line, True, self.text_c)
            self.screen.blit(surf, (x + 10, yy))
            yy += self.small_font.get_linesize() + 2
        # Scroll indicator
        if total > visible:
            bar_h = h - 8
            track_x = x + w - 10
            pygame.draw.rect(self.screen, (200, 200, 200), (track_x, y + 4, 4, bar_h))
            max_off = max(1, total - visible)
            thumb_h = max(10, int(bar_h * (visible / total)))
            thumb_y = y + 4 + int((offset / max_off) * (bar_h - thumb_h))
            pygame.draw.rect(self.screen, (120, 120, 120), (track_x, thumb_y, 4, thumb_h))

    def render(self, ax: int, ay: int, gx: int, gy: int, t: int, skill: str, action: str, reward: float, total_reward: float, comm_symbols: str = "", comm_seq: str = "", token_probs: list[tuple[str, float]] | None = None, plan_vec: list[float] | None = None, reason_vec: list[float] | None = None, action_log: list[str] | None = None, key_pos: tuple[int, int] | None = None, has_key: bool = False, walls: list[tuple[int, int]] | None = None, hazards: list[tuple[int, int]] | None = None, keys: list[tuple[int, int]] | None = None, collected: list[bool] | None = None, known: set[tuple[int, int]] | None = None, door_known: bool = True, free: list[tuple[int, int]] | None = None, blocks: list[tuple[int, int]] | None = None, turrets: list[tuple[int, int]] | None = None, beams: list[tuple[int, int]] | None = None, picked_key_index: int | None = None, keys_collected: int | None = None, keys_total: int | None = None, status_text: str | None = None, agents: list[tuple[int, int]] | None = None) -> bool:
        if not self.handle_events():
            return False
        # Track keys collected for HUD
        self._keys_collected_state = (keys_collected, keys_total)
        # Flash message when picking a key
        if picked_key_index is not None:
            self._pick_flash = 18
            self._pick_idx = picked_key_index
        # Auto-follow camera on primary agent
        self._center_camera_on(ax, ay)
        self.draw_grid()
        # Background elements: draw explored free space, then walls/hazards
        self.draw_free(free)
        self.draw_walls_hazards_keys(walls=walls, hazards=hazards, keys=None, collected=None)
        # Active beams overlay before agent/keys
        self.draw_beams(beams)
        # Unknown overlay (fog-of-war)
        self.overlay_unknown(known)
        # Draw blocks on top so they never disappear under fog
        self.draw_blocks(blocks)
        kx, ky = (key_pos if key_pos is not None else (None, None))
        # Draw primary agent and door
        self.draw_agent_goal(ax, ay, gx, gy, kx=kx, ky=ky, has_key=has_key, door_known=door_known)
        # Draw additional agents (if any)
        if agents:
            for (ax2, ay2) in agents:
                if (ax2, ay2) == (ax, ay):
                    continue
                axp = self.margin + ax2 * self.cell + self.cell // 2
                ayp = self.margin + ay2 * self.cell + self.cell // 2
                if getattr(self, 'minimal_render', False):
                    pygame.draw.circle(self.screen, (20, 120, 200), (axp, ayp), max(2, self.cell // 3))
                else:
                    asurf = self.tile_font.render("A", True, (20, 120, 200))
                    arect = asurf.get_rect(center=(axp, ayp))
                    self.screen.blit(asurf, arect)
        # Draw keys
        self.draw_keys(keys, collected)
        # Draw turrets last so T sits above overlays
        self.draw_turrets(turrets)
        # Re-draw additional agents on top so keys/turrets don't hide them
        if agents:
            for (ax2, ay2) in agents:
                if (ax2, ay2) == (ax, ay):
                    continue
                axp = self.margin + ax2 * self.cell + self.cell // 2
                ayp = self.margin + ay2 * self.cell + self.cell // 2
                if getattr(self, 'minimal_render', False):
                    pygame.draw.circle(self.screen, (20, 120, 200), (axp, ayp), max(2, self.cell // 3))
                else:
                    asurf = self.tile_font.render("A", True, (20, 120, 200))
                    arect = asurf.get_rect(center=(axp, ayp))
                    self.screen.blit(asurf, arect)
        panel_x = self.play_width + self.margin
        panel_w = self.panel_width - 2 * self.margin
        ht = max(1, int(getattr(self, 'hud_throttle', 2)))
        throttled = (self._hud_tick % ht) != 0 or getattr(self, 'minimal_render', False)
        measured_fps = self.clock.get_fps()
        cursor_y = self.draw_hud(t, skill, action, reward, total_reward, comm_symbols=comm_symbols, comm_seq=comm_seq, token_probs=([] if throttled else token_probs), status_text=status_text, measured_fps=measured_fps)
        cursor_y += 8
        panel_h = 60
        if not throttled and plan_vec:
            self.draw_bar_graph(plan_vec, panel_x, cursor_y, panel_w, panel_h, self.plan_c, "Plan vector (first 24)")
            cursor_y += panel_h + 8
        if not throttled and reason_vec:
            self.draw_bar_graph(reason_vec, panel_x, cursor_y, panel_w, panel_h, self.reason_c, "Reason vector (first 24)")
            cursor_y += panel_h + 8
        # Pick flash overlay
        if getattr(self, '_pick_flash', 0) > 0:
            msg = f"Picked key #{getattr(self, '_pick_idx', 0)+1}"
            surf = self.font.render(msg, True, (255, 220, 0))
            rect = surf.get_rect(center=(self.play_width // 2, self.margin // 2 + 10))
            self.screen.blit(surf, rect)
            self._pick_flash -= 1
        # Rolling action/skill log within side panel
        log_top = cursor_y
        log_h = max(120, self.surface_h - log_top - self.margin)
        if not throttled and action_log:
            self._log_lines = action_log
            visible_lines = 8
            max_off = max(0, len(self._log_lines) - visible_lines)
            self._action_log_offset = min(self._action_log_offset, max_off)
            self.draw_log(action_log, panel_x, log_top, panel_w, log_h, offset=self._action_log_offset, visible=visible_lines)
        # Update caption with FPS occasionally
        self._caption_counter = (self._caption_counter + 1) % 1000000
        if self._caption_counter % max(5, ht * 10) == 0:
            fps_now = self.clock.get_fps()
            try:
                pygame.display.set_caption(f"Gridworld Skill Chaining — {fps_now:.1f} FPS")
            except Exception:
                pass
        pygame.display.flip()
        self.clock.tick(self.fps)
        self._hud_tick = (self._hud_tick + 1) % 1_000_000
        # If paused, block here until resumed
        return self.wait_if_paused()

    def close(self):
        try:
            pygame.quit()
        except Exception:
            pass
