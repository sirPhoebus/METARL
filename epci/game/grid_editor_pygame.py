from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Tuple, Set, Optional

import pygame


SAVE_DIR = os.path.join(os.path.dirname(__file__), 'custom_grids')


@dataclass
class GridLayout:
    name: str = 'untitled'
    size: int = 10
    agent: Tuple[int, int] = (0, 0)
    door: Tuple[int, int] = (1, 1)
    walls: List[Tuple[int, int]] = None
    hazards: List[Tuple[int, int]] = None
    blocks: List[Tuple[int, int]] = None
    keys: List[Tuple[int, int]] = None
    turrets: List[Tuple[int, int]] = None
    lock_order: Optional[List[int]] = None
    hazards_move_every: int = 3
    vision_radius: Optional[int] = None
    turret_period: int = 6
    turret_duration: int = 2

    def __post_init__(self):
        self.walls = list(self.walls or [])
        self.hazards = list(self.hazards or [])
        self.blocks = list(self.blocks or [])
        self.keys = list(self.keys or [])
        self.turrets = list(self.turrets or [])
        if self.lock_order is not None:
            self.lock_order = [int(x) for x in self.lock_order]

    def to_json(self) -> str:
        obj = asdict(self)
        return json.dumps(obj, indent=2)

    @staticmethod
    def from_file(path: str) -> 'GridLayout':
        with open(path, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        return GridLayout(
            name=obj.get('name', os.path.splitext(os.path.basename(path))[0]),
            size=int(obj.get('size', 10)),
            agent=tuple(obj.get('agent', (0, 0))),
            door=tuple(obj.get('door', (1, 1))),
            walls=[tuple(p) for p in obj.get('walls', [])],
            hazards=[tuple(p) for p in obj.get('hazards', [])],
            blocks=[tuple(p) for p in obj.get('blocks', [])],
            keys=[tuple(p) for p in obj.get('keys', [])],
            turrets=[tuple(p) for p in obj.get('turrets', [])],
            lock_order=[int(x) for x in obj.get('lock_order', [])] if obj.get('lock_order') is not None else None,
            hazards_move_every=int(obj.get('hazards_move_every', 3)),
            vision_radius=(int(obj['vision_radius']) if obj.get('vision_radius') is not None else None),
            turret_period=int(obj.get('turret_period', 6)),
            turret_duration=int(obj.get('turret_duration', 2)),
        )


class Editor:
    def __init__(self, layout: Optional[GridLayout] = None, cell: int = 32):
        pygame.init()
        pygame.font.init()
        self.layout = layout or GridLayout()
        self.cell = int(cell)
        self.margin = 12
        # Fixed window dims and UI frame
        self.win_w = 1440
        self.win_h = 1024
        self.panel_h = 260
        self.sb = 16
        self.font = pygame.font.SysFont('consolas', 18)
        self.small = pygame.font.SysFont('consolas', 14)
        self.tile_font = pygame.font.SysFont('consolas', max(12, int(self.cell * 0.6)))
        self.clock = pygame.time.Clock()
        self.fps = 60
        self.colors = {
            'bg': (245, 245, 245),
            'grid': (210, 210, 210),
            'wall': (80, 80, 80),
            'hazard': (220, 60, 60),
            'block': (110, 85, 60),
            'agent': (66, 135, 245),
            'door': (77, 201, 112),
            'text': (20, 20, 20),
            'panel': (232, 232, 232),
        }
        self.tools = ['agent', 'door', 'wall', 'hazard', 'block', 'key', 'turret', 'erase']
        self.tool = 'wall'
        self.message = ''
        self.input_mode = False
        self.input_buffer = ''
        self.input_prompt = ''
        # Scrolling state must be defined before initial layout calc
        self.scroll_x = 0
        self.scroll_y = 0
        self.drag_vsb = False
        self.drag_hsb = False
        self.drag_off = 0

        self._recalc_window()

    def _recalc_window(self):
        # Fixed window size
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption('Grid Editor')
        # Viewport for grid (reserve scrollbars)
        self.viewport_x = self.margin
        self.viewport_y = self.margin
        self.viewport_w = max(100, self.win_w - 2 * self.margin - self.sb - 2)
        self.viewport_h = max(100, self.win_h - self.panel_h - 2 * self.margin - self.sb - 2)
        # Prepare content surface
        self._ensure_grid_surface()
        # Clamp scroll
        self.scroll_x = min(self.scroll_x, max(0, self.content_w - self.viewport_w))
        self.scroll_y = min(self.scroll_y, max(0, self.content_h - self.viewport_h))

    def _ensure_grid_surface(self):
        self.content_w = self.layout.size * self.cell + self.margin * 2
        self.content_h = self.layout.size * self.cell + self.margin * 2
        self.grid_surface = pygame.Surface((self.content_w, self.content_h))

    # ---- Helpers ----
    def grid_at(self, px: int, py: int) -> Optional[Tuple[int, int]]:
        # Only if within viewport
        vx0, vy0 = self.margin, self.margin
        if not (vx0 <= px < vx0 + self.viewport_w and vy0 <= py < vy0 + self.viewport_h):
            return None
        cx = self.scroll_x + (px - vx0)
        cy = self.scroll_y + (py - vy0)
        gx = (cx - self.margin) // self.cell
        gy = (cy - self.margin) // self.cell
        if 0 <= gx < self.layout.size and 0 <= gy < self.layout.size:
            return (int(gx), int(gy))
        return None

    def toggle_item(self, coll: List[Tuple[int, int]], pos: Tuple[int, int]) -> None:
        if pos in coll:
            coll.remove(pos)
        else:
            coll.append(pos)

    def set_unique(self, attr: str, pos: Tuple[int, int]):
        setattr(self.layout, attr, pos)
        # Remove conflicting items from collections (avoid overlap for clarity)
        for coll_attr in ['walls', 'hazards', 'blocks', 'keys']:
            coll = getattr(self.layout, coll_attr)
            if pos in coll:
                coll.remove(pos)

    def place_item(self, pos: Tuple[int, int]):
        if self.tool == 'erase':
            for attr in ['walls', 'hazards', 'blocks', 'keys', 'turrets']:
                coll = getattr(self.layout, attr)
                if pos in coll:
                    coll.remove(pos)
            if self.layout.agent == pos:
                self.layout.agent = (0, 0)
            if self.layout.door == pos:
                self.layout.door = (1, 1)
            return
        if self.tool == 'wall':
            self.toggle_item(self.layout.walls, pos)
        elif self.tool == 'hazard':
            self.toggle_item(self.layout.hazards, pos)
        elif self.tool == 'block':
            self.toggle_item(self.layout.blocks, pos)
        elif self.tool == 'key':
            # Avoid duplicates; keep order of keys as placement order
            if pos in self.layout.keys:
                self.layout.keys.remove(pos)
            else:
                self.layout.keys.append(pos)
        elif self.tool == 'turret':
            self.toggle_item(self.layout.turrets, pos)
        elif self.tool == 'agent':
            self.set_unique('agent', pos)
        elif self.tool == 'door':
            self.set_unique('door', pos)

    # ---- Persistence ----
    def ensure_save_dir(self):
        os.makedirs(SAVE_DIR, exist_ok=True)

    def save(self, name: Optional[str] = None):
        self.ensure_save_dir()
        if name:
            self.layout.name = name
        if not self.layout.name or self.layout.name == 'untitled':
            self.layout.name = time.strftime('grid_%Y%m%d_%H%M%S')
        path = os.path.join(SAVE_DIR, f"{self.layout.name}.json")
        with open(path, 'w', encoding='utf-8') as f:
            f.write(self.to_json_obj())
        self.message = f"Saved: {path}"

    def to_json_obj(self) -> str:
        obj = {
            'name': self.layout.name,
            'size': int(self.layout.size),
            'agent': list(self.layout.agent),
            'door': list(self.layout.door),
            'walls': [list(p) for p in self.layout.walls],
            'hazards': [list(p) for p in self.layout.hazards],
            'blocks': [list(p) for p in self.layout.blocks],
            'keys': [list(p) for p in self.layout.keys],
            'turrets': [list(p) for p in self.layout.turrets],
            'lock_order': list(range(len(self.layout.keys))) if self.layout.lock_order is None else list(self.layout.lock_order),
            'hazards_move_every': int(self.layout.hazards_move_every),
            'vision_radius': (int(self.layout.vision_radius) if self.layout.vision_radius is not None else None),
            'turret_period': int(self.layout.turret_period),
            'turret_duration': int(self.layout.turret_duration),
        }
        return json.dumps(obj, indent=2)

    def load_by_name(self, name: str) -> bool:
        path = os.path.join(SAVE_DIR, f"{name}.json")
        if not os.path.isfile(path):
            self.message = f"Not found: {path}"
            return False
        layout = GridLayout.from_file(path)
        self.layout = layout
        self._recalc_window()
        self.message = f"Loaded: {name}"
        return True

    # ---- UI ----
    def draw_grid(self):
        # Draw full grid to off-screen surface
        self.grid_surface.fill(self.colors['bg'])
        n = self.layout.size
        for i in range(n + 1):
            x = self.margin + i * self.cell
            y0 = self.margin
            y1 = self.margin + n * self.cell
            pygame.draw.line(self.grid_surface, self.colors['grid'], (x, y0), (x, y1), 1)
            y = self.margin + i * self.cell
            x0 = self.margin
            x1 = self.margin + n * self.cell
            pygame.draw.line(self.grid_surface, self.colors['grid'], (x0, y), (x1, y), 1)

        # walls
        for (wx, wy) in self.layout.walls:
            rx = self.margin + wx * self.cell
            ry = self.margin + wy * self.cell
            pygame.draw.rect(self.grid_surface, self.colors['wall'], (rx + 1, ry + 1, self.cell - 2, self.cell - 2))
        # hazards
        for (hx, hy) in self.layout.hazards:
            cx = self.margin + hx * self.cell + self.cell // 2
            cy = self.margin + hy * self.cell + self.cell // 2
            surf = self.tile_font.render('M', True, (0, 0, 0))
            rect = surf.get_rect(center=(cx, cy))
            self.grid_surface.blit(surf, rect)
        # blocks
        for (bx, by) in self.layout.blocks:
            rx = self.margin + bx * self.cell
            ry = self.margin + by * self.cell
            pygame.draw.rect(self.grid_surface, self.colors['block'], (rx + 3, ry + 3, self.cell - 6, self.cell - 6))
        # turrets
        for (tx, ty) in self.layout.turrets:
            cx = self.margin + tx * self.cell + self.cell // 2
            cy = self.margin + ty * self.cell + self.cell // 2
            ts = self.tile_font.render('T', True, (200, 60, 20))
            trec = ts.get_rect(center=(cx, cy))
            self.grid_surface.blit(ts, trec)
        # keys
        for idx, (kx, ky) in enumerate(self.layout.keys):
            cx = self.margin + kx * self.cell + self.cell // 2
            cy = self.margin + ky * self.cell + self.cell // 2
            surf = self.tile_font.render('K', True, (240, 200, 60))
            rect = surf.get_rect(center=(cx, cy))
            self.grid_surface.blit(surf, rect)
            lab = self.small.render(str(idx + 1), True, (0, 0, 0))
            self.grid_surface.blit(lab, (cx + self.cell // 4 - 4, cy - self.cell // 2 + 2))
        # agent and door last
        ax, ay = self.layout.agent
        gx, gy = self.layout.door
        acx = self.margin + ax * self.cell + self.cell // 2
        acy = self.margin + ay * self.cell + self.cell // 2
        gcx = self.margin + gx * self.cell + self.cell // 2
        gcy = self.margin + gy * self.cell + self.cell // 2
        asurf = self.tile_font.render('A', True, self.colors['agent'])
        adst = asurf.get_rect(center=(acx, acy))
        self.grid_surface.blit(asurf, adst)
        dsurf = self.tile_font.render('D', True, (0, 0, 0))
        ddst = dsurf.get_rect(center=(gcx, gcy))
        self.grid_surface.blit(dsurf, ddst)

        # Blit visible slice to viewport and draw scrollbars
        self.screen.fill(self.colors['bg'])
        view = pygame.Rect(self.scroll_x, self.scroll_y, self.viewport_w, self.viewport_h)
        self.screen.blit(self.grid_surface, (self.margin, self.margin), area=view)
        pygame.draw.rect(self.screen, (180, 180, 180), (self.margin - 1, self.margin - 1, self.viewport_w + 2, self.viewport_h + 2), 1)
        self._draw_scrollbars()

    def _draw_scrollbars(self):
        # Horizontal scrollbar
        track_x = self.margin
        track_y = self.margin + self.viewport_h + 2
        track_w = self.viewport_w
        pygame.draw.rect(self.screen, (230, 230, 230), (track_x, track_y, track_w, self.sb))
        if self.content_w <= self.viewport_w:
            thumb_w = track_w
            thumb_x = track_x
        else:
            ratio = self.viewport_w / self.content_w
            thumb_w = max(30, int(track_w * ratio))
            max_scroll = self.content_w - self.viewport_w
            thumb_x = track_x + int((track_w - thumb_w) * (self.scroll_x / max_scroll))
        pygame.draw.rect(self.screen, (180, 180, 180), (thumb_x, track_y, thumb_w, self.sb))
        self.hsb_rect = pygame.Rect(track_x, track_y, track_w, self.sb)
        self.hsb_thumb = pygame.Rect(thumb_x, track_y, thumb_w, self.sb)

        # Vertical scrollbar
        vtrack_x = self.margin + self.viewport_w + 2
        vtrack_y = self.margin
        vtrack_h = self.viewport_h
        pygame.draw.rect(self.screen, (230, 230, 230), (vtrack_x, vtrack_y, self.sb, vtrack_h))
        if self.content_h <= self.viewport_h:
            th = vtrack_h
            ty = vtrack_y
        else:
            ratio = self.viewport_h / self.content_h
            th = max(30, int(vtrack_h * ratio))
            max_sy = self.content_h - self.viewport_h
            ty = vtrack_y + int((vtrack_h - th) * (self.scroll_y / max_sy))
        pygame.draw.rect(self.screen, (180, 180, 180), (vtrack_x, ty, self.sb, th))
        self.vsb_rect = pygame.Rect(vtrack_x, vtrack_y, self.sb, vtrack_h)
        self.vsb_thumb = pygame.Rect(vtrack_x, ty, self.sb, th)

    def draw_palette(self):
        left = self.margin
        top = self.margin + self.viewport_h + self.sb + 8
        w = self.win_w - self.margin * 2
        h = self.panel_h - 16
        pygame.draw.rect(self.screen, self.colors['panel'], (left, top, w, h))
        # Tool buttons (text labels)
        labels = [
            ('1 Agent', 'agent'),
            ('2 Door', 'door'),
            ('3 Wall', 'wall'),
            ('4 Monster', 'hazard'),
            ('5 Block', 'block'),
            ('6 Key', 'key'),
            ('7 Turret', 'turret'),
            ('8 Erase', 'erase'),
        ]
        x = left + 8
        y = top + 8
        for text, tool in labels:
            surf = self.small.render(text, True, self.colors['text'])
            self.screen.blit(surf, (x, y))
            y += 20
        # Info + commands
        cmds = [
            'S: Save  L: Load  R: Rename',
            '[ / ]: Resize  C: Clear walls  K: Clear keys',
            'H/J: +/- hazard move cadence   V: set vision radius',
            'Y/U: turret period -/+   G/T: turret duration -/+',
            'ESC: Quit',
        ]
        y = top + 8
        x = left + 180
        for c in cmds:
            surf = self.small.render(c, True, self.colors['text'])
            self.screen.blit(surf, (x, y))
            y += 20
        # Status line
        status = f"name={self.layout.name} size={self.layout.size} keys={len(self.layout.keys)} walls={len(self.layout.walls)} monsters={len(self.layout.hazards)} blocks={len(self.layout.blocks)} turrets={len(self.layout.turrets)} move_every={self.layout.hazards_move_every} vision={self.layout.vision_radius} t_per={self.layout.turret_period} t_dur={self.layout.turret_duration} tool={self.tool}"
        surf = self.small.render(status, True, (10, 10, 10))
        self.screen.blit(surf, (left + 8, top + h - 22))
        if self.message:
            msg = self.small.render(self.message, True, (0, 100, 0))
            self.screen.blit(msg, (left + 8, top + h - 40))

    def prompt_input(self, prompt: str, initial: str = ''):
        self.input_mode = True
        self.input_buffer = initial
        self.input_prompt = prompt

    def draw_input_overlay(self):
        # translucent overlay
        s = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        s.fill((0, 0, 0, 120))
        self.screen.blit(s, (0, 0))
        text = f"{self.input_prompt}: {self.input_buffer}"
        surf = self.font.render(text, True, (255, 255, 255))
        rect = surf.get_rect(center=(self.screen.get_width() // 2, self.screen.get_height() // 2))
        self.screen.blit(surf, rect)

    def set_tool_by_key(self, key):
        mapping = {
            pygame.K_1: 'agent',
            pygame.K_2: 'door',
            pygame.K_3: 'wall',
            pygame.K_4: 'hazard',
            pygame.K_5: 'block',
            pygame.K_6: 'key',
            pygame.K_7: 'turret',
            pygame.K_8: 'erase',
        }
        if key in mapping:
            self.tool = mapping[key]

    def clear_category(self, cat: str):
        if cat == 'walls':
            self.layout.walls.clear()
        elif cat == 'hazards':
            self.layout.hazards.clear()
        elif cat == 'blocks':
            self.layout.blocks.clear()
        elif cat == 'keys':
            self.layout.keys.clear()

    def handle_keydown(self, event: pygame.event.Event):
        if self.input_mode:
            if event.key == pygame.K_RETURN:
                # finalize input
                prompt = self.input_prompt.lower()
                val = self.input_buffer.strip()
                self.input_mode = False
                if prompt.startswith('save as'):
                    self.save(val)
                elif prompt.startswith('load name'):
                    self.load_by_name(val)
                elif prompt.startswith('rename'):
                    self.layout.name = (val or self.layout.name)
                elif prompt.startswith('vision radius'):
                    if val == '' or val.lower() == 'none':
                        self.layout.vision_radius = None
                    else:
                        try:
                            self.layout.vision_radius = int(val)
                        except Exception:
                            self.message = 'Invalid vision radius'
                return
            elif event.key == pygame.K_ESCAPE:
                self.input_mode = False
                return
            elif event.key == pygame.K_BACKSPACE:
                self.input_buffer = self.input_buffer[:-1]
                return
            else:
                ch = event.unicode
                if ch and ch.isprintable():
                    self.input_buffer += ch
                return

        # Non-input mode
        if event.key == pygame.K_ESCAPE:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            return
        if event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7):
            self.set_tool_by_key(event.key)
            return
        if event.key == pygame.K_s:
            self.prompt_input('Save as name', self.layout.name)
            return
        if event.key == pygame.K_l:
            # show available
            self.ensure_save_dir()
            files = [os.path.splitext(f)[0] for f in os.listdir(SAVE_DIR) if f.endswith('.json')]
            self.message = f"Available: {', '.join(sorted(files))}" if files else 'No saved grids yet'
            self.prompt_input('Load name', '')
            return
        if event.key == pygame.K_r:
            self.prompt_input('Rename', self.layout.name)
            return
        if event.key == pygame.K_LEFTBRACKET:
            self.layout.size = max(3, int(self.layout.size) - 1)
            self._recalc_window()
            return
        if event.key == pygame.K_RIGHTBRACKET:
            self.layout.size = min(64, int(self.layout.size) + 1)
            self._recalc_window()
            return
        if event.key == pygame.K_c:
            self.clear_category('walls')
            return
        if event.key == pygame.K_k:
            self.clear_category('keys')
            return
        if event.key == pygame.K_h:
            self.layout.hazards_move_every = max(1, int(self.layout.hazards_move_every) - 1)
            return
        if event.key == pygame.K_j:
            self.layout.hazards_move_every = min(20, int(self.layout.hazards_move_every) + 1)
            return
        # Turret timing
        if event.key == pygame.K_y:
            self.layout.turret_period = max(1, int(self.layout.turret_period) - 1)
            return
        if event.key == pygame.K_u:
            self.layout.turret_period = min(50, int(self.layout.turret_period) + 1)
            return
        if event.key == pygame.K_t:
            self.layout.turret_duration = max(1, min(int(self.layout.turret_duration) + 1, int(self.layout.turret_period)))
            return
        if event.key == pygame.K_g:
            self.layout.turret_duration = max(1, int(self.layout.turret_duration) - 1)
            return
        if event.key == pygame.K_v:
            cur = '' if self.layout.vision_radius is None else str(self.layout.vision_radius)
            self.prompt_input('Vision radius (blank/None to clear)', cur)
            return
        # Scroll with arrow keys
        if event.key == pygame.K_UP:
            self.scroll_y = max(0, self.scroll_y - self.cell)
            return
        if event.key == pygame.K_DOWN:
            self.scroll_y = min(max(0, self.content_h - self.viewport_h), self.scroll_y + self.cell)
            return
        if event.key == pygame.K_LEFT:
            self.scroll_x = max(0, self.scroll_x - self.cell)
            return
        if event.key == pygame.K_RIGHT:
            self.scroll_x = min(max(0, self.content_w - self.viewport_w), self.scroll_x + self.cell)
            return

    def run(self):
        dragging = False
        last_pos = None
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    self.handle_keydown(event)
                if event.type == pygame.MOUSEWHEEL and not self.input_mode:
                    mods = pygame.key.get_mods()
                    if mods & pygame.KMOD_SHIFT:
                        self.scroll_x -= event.y * (self.cell * 2)
                        self.scroll_x = max(0, min(self.scroll_x, max(0, self.content_w - self.viewport_w)))
                    else:
                        self.scroll_y -= event.y * (self.cell * 2)
                        self.scroll_y = max(0, min(self.scroll_y, max(0, self.content_h - self.viewport_h)))
                if event.type == pygame.MOUSEBUTTONDOWN and not self.input_mode:
                    if event.button in (1, 3):
                        # Scrollbar thumbs
                        if hasattr(self, 'hsb_thumb') and self.hsb_thumb.collidepoint(event.pos):
                            self.drag_hsb = True
                            self.drag_off = event.pos[0] - self.hsb_thumb.x
                            continue
                        if hasattr(self, 'vsb_thumb') and self.vsb_thumb.collidepoint(event.pos):
                            self.drag_vsb = True
                            self.drag_off = event.pos[1] - self.vsb_thumb.y
                            continue
                        gp = self.grid_at(*event.pos)
                        if gp is not None:
                            if event.button == 3:
                                self.tool = 'erase'
                            self.place_item(gp)
                            dragging = True
                            last_pos = gp
                if event.type == pygame.MOUSEBUTTONUP:
                    dragging = False
                    last_pos = None
                    self.drag_hsb = False
                    self.drag_vsb = False
                if event.type == pygame.MOUSEMOTION and dragging and not self.input_mode:
                    gp = self.grid_at(*event.pos)
                    if gp is not None and gp != last_pos:
                        self.place_item(gp)
                        last_pos = gp
                if event.type == pygame.MOUSEMOTION and not self.input_mode:
                    if self.drag_hsb and hasattr(self, 'hsb_rect'):
                        track_x = self.hsb_rect.x
                        track_w = self.hsb_rect.w
                        tw = self.hsb_thumb.w
                        tx = max(track_x, min(event.pos[0] - self.drag_off, track_x + track_w - tw))
                        self.hsb_thumb.x = tx
                        if self.content_w > self.viewport_w:
                            max_scroll = self.content_w - self.viewport_w
                            frac = (tx - track_x) / (track_w - tw)
                            self.scroll_x = int(frac * max_scroll)
                    if self.drag_vsb and hasattr(self, 'vsb_rect'):
                        track_y = self.vsb_rect.y
                        track_h = self.vsb_rect.h
                        th = self.vsb_thumb.h
                        ty = max(track_y, min(event.pos[1] - self.drag_off, track_y + track_h - th))
                        self.vsb_thumb.y = ty
                        if self.content_h > self.viewport_h:
                            max_sy = self.content_h - self.viewport_h
                            frac = (ty - track_y) / (track_h - th)
                            self.scroll_y = int(frac * max_sy)

            self._ensure_grid_surface()
            self.draw_grid()
            self.draw_palette()
            if self.input_mode:
                self.draw_input_overlay()
            pygame.display.flip()
            self.clock.tick(self.fps)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Gridworld Editor')
    parser.add_argument('--size', type=int, default=None, help='Initial grid size (3..64)')
    parser.add_argument('--name', type=str, default='', help='Initial grid name')
    parser.add_argument('--cell', type=int, default=32, help='Cell size in pixels')
    parser.add_argument('--load', type=str, default='', help='Load existing grid by name (from custom_grids) or by full path')
    args = parser.parse_args()

    layout = GridLayout()
    # Preload if requested
    if args.load:
        cand = args.load
        if os.path.isfile(cand):
            try:
                layout = GridLayout.from_file(cand)
                print(f"Loaded grid from: {cand}")
            except Exception as e:
                print(f"Failed to load {cand}: {e}")
        else:
            # Try name in SAVE_DIR
            name = cand
            if not name.lower().endswith('.json'):
                name = name + '.json'
            path = os.path.join(SAVE_DIR, name)
            if os.path.isfile(path):
                try:
                    layout = GridLayout.from_file(path)
                    print(f"Loaded grid: {os.path.splitext(os.path.basename(path))[0]}")
                except Exception as e:
                    print(f"Failed to load {path}: {e}")
            else:
                print(f"No such grid: {cand} (looked for file and in {SAVE_DIR})")

    if args.size is not None:
        layout.size = max(3, min(64, int(args.size)))
    if args.name:
        layout.name = args.name
    Editor(layout, cell=int(args.cell)).run()


if __name__ == '__main__':
    main()
