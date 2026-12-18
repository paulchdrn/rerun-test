"""Enregistrement Rerun (.rrd) d'une simulation RL multi-épisodes.

Scène 3D :
  * sol plat en z = 0 (+ grille) OU terrain 3D donné par un tableau d'élévations ;
  * cylindres (rayon / hauteur variables) et demi-sphères (dômes) ;
  * drones à voilure fixe = flèches 3D, id qui les suit ; un drone mort est figé,
    sa flèche devient grise et son tag passe en rouge "✖ #id".

Rewards (deux onglets) :
  * « Par terme »  : un graphe par terme, tous les agents (traits fins) + une moyenne
                     des agents vivants (trait épais) ;
  * « Par agent »  : un graphe par agent, avec tous ses termes (utile pour déboguer un agent).

Événements : vue TextLog. Colonnes : temps | entité `events/<type>/<acteur>` | niveau | message.
  => « qui a déclenché » et « quel type » sont des colonnes à part entière (entité), filtrables.

Plusieurs épisodes dans UN seul fichier : une timeline par épisode (`episode_0000`, …),
à choisir dans le sélecteur de timeline du panneau temporel.

Dépendances : numpy, rerun-sdk >= 0.23.   Ouverture : `rerun simulation.rrd`
"""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb

# --------------------------------------------------------------------------- #
# Constantes d'apparence
# --------------------------------------------------------------------------- #
DEAD_TAG_COLOR = np.array([235, 50, 50], dtype=np.uint8)
DEAD_ARROW_COLOR = np.array([90, 90, 90], dtype=np.uint8)
DEAD_PREFIX = "✖ "                       # remplacer par "X " si la police l'affiche mal
MEAN_COLOR = (245, 200, 60)              # trait épais de la moyenne (lisible en thème clair et sombre)
GROUND_COLOR = (58, 64, 72)
GRID_COLOR = (100, 110, 122)
# Dégradé d'altitude du terrain : (position 0..1, RGB)
TERRAIN_STOPS = ((0.0, (52, 92, 70)), (0.45, (118, 130, 82)), (0.75, (128, 104, 80)), (1.0, (232, 232, 238)))
_LEVELS = {"trace", "debug", "info", "warn", "error", "critical"}


# --------------------------------------------------------------------------- #
# Maillages : un gabarit unitaire, instancié en une seule opération numpy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Template:
    vertices: npt.NDArray[np.float32]   # (V, 3)
    normals: npt.NDArray[np.float32]    # (V, 3)
    triangles: npt.NDArray[np.uint32]   # (T, 3)


@lru_cache(maxsize=None)
def _unit_cylinder(n: int) -> _Template:
    """Cylindre fermé de rayon 1, hauteur 1, base en z = 0."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    lo, hi = np.column_stack([ring, np.zeros(n)]), np.column_stack([ring, np.ones(n)])
    side_n = np.column_stack([ring, np.zeros(n)])
    down, up = np.tile([0.0, 0.0, -1.0], (n, 1)), np.tile([0.0, 0.0, 1.0], (n, 1))

    # Index : [0,n) flanc bas | [n,2n) flanc haut | 2n centre bas | [2n+1,3n+1) anneau bas
    #         | 3n+1 centre haut | [3n+2,4n+2) anneau haut
    verts = np.vstack([lo, hi, [[0, 0, 0]], lo, [[0, 0, 1]], hi])
    normals = np.vstack([side_n, side_n, [[0, 0, -1]], down, [[0, 0, 1]], up])

    k = np.arange(n)
    k1 = (k + 1) % n
    cb, rb, ct, rt = 2 * n, 2 * n + 1, 3 * n + 1, 3 * n + 2
    tris = np.concatenate([
        np.column_stack([k, k1, n + k1]),
        np.column_stack([k, n + k1, n + k]),
        np.column_stack([np.full(n, cb), rb + k1, rb + k]),
        np.column_stack([np.full(n, ct), rt + k, rt + k1]),
    ])
    return _Template(verts.astype(np.float32), normals.astype(np.float32), tris.astype(np.uint32))


@lru_cache(maxsize=None)
def _unit_dome(n: int, rings: int = 12) -> _Template:
    """Demi-sphère fermée de rayon 1, équateur en z = 0, disque de base inclus."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    phi = 0.5 * np.pi * np.arange(rings) / rings
    cos_p, sin_p = np.cos(phi)[:, None], np.sin(phi)[:, None]
    body = np.stack([cos_p * np.cos(a), cos_p * np.sin(a), sin_p * np.ones(n)], axis=-1).reshape(-1, 3)
    equator = body[:n]

    pole, bc, br = rings * n, rings * n + 1, rings * n + 2
    verts = np.vstack([body, [[0, 0, 1]], [[0, 0, 0]], equator])
    normals = np.vstack([body, [[0, 0, 1]], [[0, 0, -1]], np.tile([0.0, 0.0, -1.0], (n, 1))])

    k = np.arange(n)[None, :]
    k1 = (k + 1) % n
    j = np.arange(rings - 1)[:, None]
    a0, a1, b0, b1 = j * n + k, j * n + k1, (j + 1) * n + k, (j + 1) * n + k1
    quads = np.concatenate([np.stack([a0, a1, b1], -1).reshape(-1, 3),
                            np.stack([a0, b1, b0], -1).reshape(-1, 3)])
    kk, kk1 = k[0], k1[0]
    fan = np.column_stack([(rings - 1) * n + kk, (rings - 1) * n + kk1, np.full(n, pole)])
    base = np.column_stack([np.full(n, bc), br + kk1, br + kk])
    tris = np.concatenate([quads, fan, base])
    return _Template(verts.astype(np.float32), normals.astype(np.float32), tris.astype(np.uint32))


def _instantiate(tpl: _Template, scales: np.ndarray, offsets: np.ndarray,
                 color: npt.ArrayLike) -> rr.Mesh3D:
    """Duplique `tpl` M fois (échelle + translation) et fusionne en un seul Mesh3D.

    Les normales restent valides : échelle (r, r, h) pour un cylindre, uniforme pour un dôme.
    """
    m, v = len(offsets), len(tpl.vertices)
    verts = (tpl.vertices[None] * scales[:, None, :] + offsets[:, None, :]).reshape(-1, 3)
    normals = np.broadcast_to(tpl.normals, (m, v, 3)).reshape(-1, 3)
    tris = (tpl.triangles[None] + (np.arange(m, dtype=np.uint32) * v)[:, None, None]).reshape(-1, 3)
    colors = np.repeat(np.broadcast_to(np.asarray(color, np.uint8), (m, 3)), v, axis=0)
    return rr.Mesh3D(vertex_positions=verts, vertex_normals=normals,
                     triangle_indices=tris, vertex_colors=colors)


# --------------------------------------------------------------------------- #
# Terrain et obstacles
# --------------------------------------------------------------------------- #
@dataclass
class Terrain:
    """Terrain défini sur une grille régulière.

    x : (nx,) abscisses croissantes      y : (ny,) ordonnées croissantes
    z : (ny, nx) élévations, z[j, i] = altitude en (x[i], y[j])  (convention np.meshgrid par défaut)

    Si x et y sont déjà des grilles (np.meshgrid), elles sont ramenées à des vecteurs.
    """
    x: npt.ArrayLike
    y: npt.ArrayLike
    z: npt.ArrayLike

    def __post_init__(self) -> None:
        x, y = np.asarray(self.x, np.float64), np.asarray(self.y, np.float64)
        self.x = x[0] if x.ndim == 2 else x
        self.y = y[:, 0] if y.ndim == 2 else y
        self.z = np.asarray(self.z, np.float32)
        if self.z.shape != (len(self.y), len(self.x)):
            raise ValueError(f"z doit avoir la forme (ny, nx) = {(len(self.y), len(self.x))}, reçu {self.z.shape}")
        if len(self.x) < 2 or len(self.y) < 2 or np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) <= 0):
            raise ValueError("x et y doivent être strictement croissants (au moins 2 points)")

    def height_at(self, x: npt.ArrayLike, y: npt.ArrayLike) -> np.ndarray:
        """Altitude interpolée (bilinéaire, vectorisée) : sert à poser obstacles et drones sur le terrain."""
        nx, ny = len(self.x), len(self.y)
        fx = np.interp(x, self.x, np.arange(nx))        # indices fractionnaires (bornés aux bords)
        fy = np.interp(y, self.y, np.arange(ny))
        i, j = np.minimum(fx.astype(int), nx - 2), np.minimum(fy.astype(int), ny - 2)
        tx, ty = fx - i, fy - j
        z = self.z
        return (z[j, i] * (1 - tx) * (1 - ty) + z[j, i + 1] * tx * (1 - ty)
                + z[j + 1, i] * (1 - tx) * ty + z[j + 1, i + 1] * tx * ty)

    def mesh(self, stride: int = 1) -> rr.Mesh3D:
        """Maillage triangulé coloré par altitude. `stride` > 1 sous-échantillonne (grands terrains)."""
        x, y, z = self.x[::stride], self.y[::stride], self.z[::stride, ::stride]
        ny, nx = z.shape
        gx, gy = np.meshgrid(x, y)
        verts = np.stack([gx, gy, z], axis=-1).reshape(-1, 3).astype(np.float32)

        dz_dy, dz_dx = np.gradient(z.astype(np.float64), y, x)           # normales analytiques
        normals = np.stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)], axis=-1)
        normals = (normals / np.linalg.norm(normals, axis=-1, keepdims=True)).reshape(-1, 3).astype(np.float32)

        idx = np.arange(nx * ny, dtype=np.uint32).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]   # 2 triangles / cellule (CCW vu du dessus)
        tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])

        span = float(np.ptp(z))
        t = (z - z.min()) / span if span > 0 else np.zeros_like(z)
        pos, rgb = zip(*TERRAIN_STOPS)
        rgb = np.asarray(rgb, np.float64)
        colors = np.stack([np.interp(t, pos, rgb[:, k]) for k in range(3)], axis=-1)
        return rr.Mesh3D(vertex_positions=verts, vertex_normals=normals, triangle_indices=tris,
                         vertex_colors=np.round(colors).astype(np.uint8).reshape(-1, 3))


@dataclass
class Cylinders:
    """M cylindres verticaux. `base` = centre de la face inférieure, shape (M, 3)."""
    base: npt.ArrayLike
    radius: npt.ArrayLike            # (M,)
    height: npt.ArrayLike            # (M,)
    color: npt.ArrayLike = (120, 135, 160)   # RGB unique ou (M, 3)

    def mesh(self, segments: int = 32) -> rr.Mesh3D:
        base = np.atleast_2d(np.asarray(self.base, np.float32))
        m = len(base)
        r = np.broadcast_to(np.asarray(self.radius, np.float32), (m,))
        h = np.broadcast_to(np.asarray(self.height, np.float32), (m,))
        return _instantiate(_unit_cylinder(segments), np.stack([r, r, h], axis=1), base, self.color)


@dataclass
class Domes:
    """M demi-sphères posées sur un plan horizontal. `center` = centre du disque de base, (M, 3)."""
    center: npt.ArrayLike
    radius: npt.ArrayLike            # (M,)
    color: npt.ArrayLike = (90, 170, 150)

    def mesh(self, segments: int = 32) -> rr.Mesh3D:
        center = np.atleast_2d(np.asarray(self.center, np.float32))
        r = np.broadcast_to(np.asarray(self.radius, np.float32), (len(center),))
        return _instantiate(_unit_dome(segments), np.stack([r, r, r], axis=1), center, self.color)


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def forward_from_quat(quat_xyzw: npt.ArrayLike) -> np.ndarray:
    """Axe avant (x du repère corps) en repère monde, pour des quaternions (N, 4) en ordre xyzw."""
    x, y, z, w = np.asarray(quat_xyzw, np.float64).T
    return np.column_stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def _palette(n: int, hue_offset: float = 0.0) -> np.ndarray:
    """n couleurs bien séparées (pas du nombre d'or sur la teinte), shape (n, 3) uint8."""
    hues = (hue_offset + np.arange(n) * 0.61803398875) % 1.0
    rgb = np.array([colorsys.hsv_to_rgb(h, 0.65, 0.95) for h in hues]).reshape(n, 3)
    return np.round(rgb * 255).astype(np.uint8)


def _slug(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", str(text))


# --------------------------------------------------------------------------- #
# Enregistreur
# --------------------------------------------------------------------------- #
class SimRecorder:
    """Écrit une simulation multi-épisodes dans un unique fichier .rrd.

    Usage :
        with SimRecorder("sim.rrd", agent_ids=range(8), reward_terms=["progress", "energy"]) as rec:
            for ep in range(n_episodes):
                rec.begin_episode(ep, cylinders=..., domes=...)
                for each step:
                    rec.log_step(t, pos, heading, alive, {"progress": ..., "energy": ...})
                    rec.log_event(t, "waypoint", "cible atteinte", agent=3)
                rec.end_episode(t)

    Hypothèses : nombre d'agents constant ; terrain identique pour tous les épisodes (loggé en statique).
    """

    def __init__(
        self,
        path: str,
        agent_ids: Sequence[int | str],
        reward_terms: Sequence[str],
        *,
        terrain: Terrain | None = None,
        app_id: str = "rl_simulation",
        arrow_length: float = 20.0,
        ground_half_size: float = 1000.0,     # sol plat uniquement
        grid_spacing: float = 100.0,          # sol plat uniquement
        terrain_stride: int = 1,
        log_every: int = 1,
        mesh_segments: int = 32,
        show_agent_lines: bool = True,        # False : ne garde que la moyenne dans l'onglet « Par terme »
        per_agent_plots: bool | None = None,  # None : activé si <= 16 agents (1 log supplémentaire / agent / pas)
        auto_death_events: bool = True,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.n = len(self.agent_ids)
        self.reward_terms = tuple(reward_terms)
        self.arrow_length = arrow_length
        self.log_every = max(1, log_every)
        self.mesh_segments = mesh_segments
        self.show_agent_lines = show_agent_lines
        self.per_agent_plots = self.n <= 16 if per_agent_plots is None else per_agent_plots
        self.auto_death_events = auto_death_events

        self._colors = _palette(self.n)                                      # identité visuelle des agents
        self._term_colors = _palette(len(self.reward_terms) + 1, 0.3)        # termes (+ total) dans « Par agent »
        self._agent_keys = [f"agent_{_slug(i)}" for i in self.agent_ids]
        self._tags_alive = np.array([f"#{i}" for i in self.agent_ids])
        self._tags_dead = np.array([f"{DEAD_PREFIX}#{i}" for i in self.agent_ids])
        self._timeline: str | None = None
        self._reset_state()

        rr.init(app_id)
        rr.save(path, default_blueprint=self._blueprint())
        self._log_static(terrain, terrain_stride, ground_half_size, grid_spacing)

    # ------------------------------------------------------------------ API --
    def begin_episode(self, episode: int, *, cylinders: Cylinders | None = None,
                      domes: Domes | None = None, info: str | None = None) -> None:
        """Ouvre l'épisode : nouvelle timeline + obstacles (propres à cet épisode)."""
        if self._timeline is not None:
            rr.disable_timeline(self._timeline)
        self._timeline = f"episode_{episode:04d}"      # zéro-padding => tri correct dans le sélecteur
        self._reset_state()
        self._set_time(0.0)

        if cylinders is not None:
            rr.log("world/obstacles/cylinders", cylinders.mesh(self.mesh_segments))
        if domes is not None:
            rr.log("world/obstacles/domes", domes.mesh(self.mesh_segments))
        self.log_event(0.0, "episode", f"début de l'épisode {episode}" + (f" — {info}" if info else ""))

    def log_step(self, t: float, pos: npt.ArrayLike, heading: npt.ArrayLike,
                 alive: npt.ArrayLike, rewards: Mapping[str, npt.ArrayLike]) -> None:
        """Enregistre un pas de simulation (tous les agents d'un coup, vectorisé).

        pos (N,3) | heading (N,3) direction avant (cf. `forward_from_quat`) | alive (N,) bool |
        rewards {terme: (N,)} déjà pondérés.
        """
        self._set_time(t)
        pos = np.asarray(pos, np.float32).reshape(self.n, 3)
        heading = np.asarray(heading, np.float32).reshape(self.n, 3)
        alive = np.asarray(alive, bool).reshape(self.n)

        # Un drone mort reste figé à sa dernière pose (celle du pas de la mort incluse).
        frozen = self._dead[:, None]
        pos = np.where(frozen, self._last_pos, pos)
        heading = np.where(frozen, self._last_heading, heading)
        self._last_pos, self._last_heading = pos, heading

        if self.auto_death_events:
            for idx in np.flatnonzero(~alive & ~self._dead):
                self.log_event(t, "death", "drone détruit", agent=self.agent_ids[idx], level="ERROR")
        self._dead |= ~alive

        # Rewards : (K, N). On accumule toujours, même si le pas n'est pas loggé.
        per_term = np.stack([np.asarray(rewards[k], np.float64) for k in self.reward_terms])
        total = per_term.sum(axis=0)
        self._return += total

        emit = self._step % self.log_every == 0
        self._step += 1
        if not emit:
            return

        self._log_drones(pos, heading)
        for term, values in zip(self.reward_terms, per_term):
            rr.log(f"rewards/by_term/{term}", rr.Scalars(self._with_mean(values, alive)))
        rr.log("rewards/by_term/total", rr.Scalars(self._with_mean(total, alive)))
        rr.log("rewards/by_term/return", rr.Scalars(self._with_mean(self._return, np.ones(self.n, bool))))

        if self.per_agent_plots:
            by_agent = np.vstack([per_term, total])                     # (K+1, N)
            for key, column in zip(self._agent_keys, by_agent.T):
                rr.log(f"rewards/by_agent/{key}", rr.Scalars(column))

    def log_event(self, t: float, kind: str, message: str, *, agent: int | str | None = None,
                  source: str | None = None, level: str = "INFO") -> None:
        """Ajoute une ligne au tableau d'événements.

        Colonnes visibles : temps | entité = `events/<kind>/<acteur>` | niveau | message.
        L'acteur est `agent_<id>` si `agent` est donné, sinon `source` (ex. "env", "radar_2"), sinon "env".
        """
        level = level.lower()
        if level not in _LEVELS:
            raise ValueError(f"level doit être dans {sorted(_LEVELS)}")
        self._set_time(t)
        actor = f"agent_{_slug(agent)}" if agent is not None else _slug(source or "env")
        rr.log(f"events/{_slug(kind)}/{actor}", rr.TextLog(message, level=level.upper()))

    def end_episode(self, t: float, **summary: object) -> None:
        """Clôture l'épisode avec un résumé (survivants et retour moyen ajoutés automatiquement)."""
        stats = {"survivants": f"{int((~self._dead).sum())}/{self.n}",
                 "retour_moyen": f"{float(self._return.mean()):.2f}", **summary}
        self.log_event(t, "episode", "fin de l'épisode — " + ", ".join(f"{k}={v}" for k, v in stats.items()))

    def close(self) -> None:
        if self._timeline is not None:
            rr.disable_timeline(self._timeline)
        rr.disconnect()          # ferme et vide le fichier .rrd

    def __enter__(self) -> "SimRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- internes --
    def _reset_state(self) -> None:
        self._dead = np.zeros(self.n, bool)
        self._last_pos = np.zeros((self.n, 3), np.float32)
        self._last_heading = np.tile(np.float32([1, 0, 0]), (self.n, 1))
        self._return = np.zeros(self.n, np.float64)
        self._step = 0

    def _set_time(self, t: float) -> None:
        rr.set_time(self._timeline, duration=float(t))     # temps de simulation en secondes

    @staticmethod
    def _with_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Ajoute en dernière position la moyenne de `values` sur les agents de `mask` (NaN si aucun)."""
        count = mask.sum()
        mean = values[mask].sum() / count if count else np.nan
        return np.append(values, mean)

    def _log_drones(self, pos: np.ndarray, heading: np.ndarray) -> None:
        dead = self._dead
        unit = heading / np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-9)
        vec = unit * self.arrow_length
        arrow_colors = np.where(dead[:, None], DEAD_ARROW_COLOR, self._colors)
        # Flèche centrée sur la position du drone.
        rr.log("world/drones/body", rr.Arrows3D(origins=pos - 0.5 * vec, vectors=vec,
                                                colors=arrow_colors, radii=0.04 * self.arrow_length))
        # Tag flottant : id qui suit le drone ; rouge, plus gros et "✖" quand il est mort.
        # Rayon négatif = taille en pixels écran (constante quel que soit le zoom).
        rr.log("world/drones/tags", rr.Points3D(
            pos + np.float32([0, 0, 0.5 * self.arrow_length]),
            colors=np.where(dead[:, None], DEAD_TAG_COLOR, self._colors),
            radii=np.where(dead, -6.0, -2.5),
            labels=np.where(dead, self._tags_dead, self._tags_alive).tolist(),
            show_labels=True,
        ))

    def _log_static(self, terrain: Terrain | None, stride: int, half: float, spacing: float) -> None:
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

        if terrain is not None:
            rr.log("world/ground/terrain", terrain.mesh(stride), static=True)
        else:
            corners = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]], np.float32)
            rr.log("world/ground/plane", rr.Mesh3D(
                vertex_positions=corners, triangle_indices=np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
                vertex_normals=np.tile(np.float32([0, 0, 1]), (4, 1)),
                vertex_colors=np.tile(np.uint8(GROUND_COLOR), (4, 1))), static=True)
            # Grille légèrement au-dessus du plan pour éviter le z-fighting.
            ticks = np.arange(-half, half + 0.5 * spacing, spacing, dtype=np.float32)
            z, lo, hi = 0.05, -half, half
            lines = [[[x, lo, z], [x, hi, z]] for x in ticks] + [[[lo, y, z], [hi, y, z]] for y in ticks]
            rr.log("world/ground/grid", rr.LineStrips3D(
                np.array(lines, np.float32), colors=GRID_COLOR, radii=rr.Radius.ui_points(0.5)), static=True)

        # Styles des courbes (statiques => valables pour tous les épisodes).
        # « Par terme » : N agents (couleur d'agent, trait fin) + moyenne (trait épais).
        names = [f"agent {i}" for i in self.agent_ids] + ["moyenne"]
        colors = np.vstack([self._colors, np.uint8(MEAN_COLOR)])
        widths = [1.0] * self.n + [3.0]
        visible = [self.show_agent_lines] * self.n + [True]
        style = rr.SeriesLines(colors=colors, names=names, widths=widths, visible_series=visible)
        for term in (*self.reward_terms, "total", "return"):
            rr.log(f"rewards/by_term/{term}", style, static=True)

        # « Par agent » : un style commun, un terme = une série ; le total est plus épais.
        if self.per_agent_plots:
            series = SimRecorder._series_names(self.reward_terms)
            style = rr.SeriesLines(colors=self._term_colors, names=series,
                                   widths=[1.5] * len(self.reward_terms) + [3.0])
            for key in self._agent_keys:
                rr.log(f"rewards/by_agent/{key}", style, static=True)

    @staticmethod
    def _series_names(terms: Sequence[str]) -> list[str]:
        return [*terms, "total"]

    def _blueprint(self) -> rrb.Blueprint:
        titles = {"total": "Reward total", "return": "Retour cumulé"}
        by_term = rrb.Grid(
            *[rrb.TimeSeriesView(origin=f"rewards/by_term/{term}", name=titles.get(term, term),
                                 plot_legend=rrb.PlotLegend(visible=term in titles))
              for term in (*self.reward_terms, "total", "return")],
            grid_columns=2, name="Par terme",
        )
        tabs = [by_term]
        if self.per_agent_plots:
            tabs.append(rrb.Grid(
                *[rrb.TimeSeriesView(origin=f"rewards/by_agent/{key}", name=f"agent {i}",
                                     plot_legend=rrb.PlotLegend(visible=k == 0))   # légende sur le 1er graphe
                  for k, (i, key) in enumerate(zip(self.agent_ids, self._agent_keys))],
                grid_columns=2, name="Par agent",
            ))
        rewards = rrb.Tabs(*tabs, name="Rewards") if len(tabs) > 1 else by_term

        return rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="world", name="Simulation 3D"),
                rrb.Vertical(rewards, rrb.TextLogView(origin="events", name="Événements"), row_shares=[3, 2]),
                column_shares=[3, 2],
            ),
            rrb.TimePanel(state="expanded"),
            rrb.SelectionPanel(state="collapsed"),
        )


# --------------------------------------------------------------------------- #
# Démo synthétique : terrain vallonné, 3 épisodes, 5 drones qui tournent et meurent au hasard
# --------------------------------------------------------------------------- #
def _demo(path: str = "simulation.rrd") -> None:
    rng = np.random.default_rng(0)
    n, dt, steps = 5, 0.1, 300
    terms = ["progress", "altitude", "energy"]

    x, y = np.linspace(-500, 500, 160), np.linspace(-500, 500, 160)
    gx, gy = np.meshgrid(x, y)
    elevation = 35 * np.sin(gx / 120) * np.cos(gy / 90) + 60 * np.exp(-((gx - 150) ** 2 + (gy + 100) ** 2) / 120**2)
    terrain = Terrain(x, y, elevation)

    with SimRecorder(path, agent_ids=range(n), reward_terms=terms, terrain=terrain) as rec:
        for ep in range(3):
            m = 8
            cx, cy = rng.uniform(-400, 400, (2, m))
            cyl = Cylinders(base=np.c_[cx, cy, terrain.height_at(cx, cy)],
                            radius=rng.uniform(10, 30, m), height=rng.uniform(40, 150, m))
            dx, dy = rng.uniform(-400, 400, (2, 3))
            dome = Domes(center=np.c_[dx, dy, terrain.height_at(dx, dy)], radius=rng.uniform(40, 80, 3))
            rec.begin_episode(ep, cylinders=cyl, domes=dome, info=f"seed={ep}")

            phase = rng.uniform(0, 2 * np.pi, n)
            radius = rng.uniform(120, 300, n)
            death_step = rng.integers(100, 600, n)        # > steps => survit
            omega = 0.1

            for k in range(steps):
                t = k * dt
                ang = phase + omega * t
                px, py = radius * np.cos(ang), radius * np.sin(ang)
                pz = terrain.height_at(px, py) + 70 + 15 * np.sin(0.3 * t + phase)
                heading = np.c_[-radius * omega * np.sin(ang), radius * omega * np.cos(ang),
                                4.5 * np.cos(0.3 * t + phase)]
                rec.log_step(t, np.c_[px, py, pz], heading, k < death_step, {
                    "progress": rng.normal(1.0, 0.2, n),
                    "altitude": -0.01 * np.abs(pz - terrain.height_at(px, py) - 70),
                    "energy": -0.05 * rng.random(n),
                })
                if k % 100 == 0 and k > 0:
                    rec.log_event(t, "checkpoint", f"checkpoint {k // 100} franchi", agent=int(rng.integers(n)))
            rec.end_episode(steps * dt)


if __name__ == "__main__":
    _demo()
