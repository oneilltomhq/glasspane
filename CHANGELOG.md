# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-23

### Added

- Fullscreen. `xdg_toplevel.set_fullscreen` and `unset_fullscreen` were
  dropped unheard, so F11 in a browser and a video's fullscreen button did
  nothing. A client that asks is now announced as
  `Event::AskedFullscreen { id, fullscreen }`, and
  `Glasspane::set_fullscreen(id, fullscreen, size)` tells a tenant it is
  fullscreen, or no longer, and its size, in one configure;
  `Tenant::fullscreen` is what it was last told. Whether to grant a request,
  and what fullscreen looks like, stay the shell's.

## [0.2.0] - 2026-10-27

### Added

- Data control: the `ext_data_control_manager_v1` and
  `zwlr_data_control_manager_v1` globals, both covering the clipboard and the
  primary selection. A data-control client reads and sets the selection
  without keyboard focus, which is what clipboard tools are for. Without them
  `wl-paste` from a terminal pane mapped an invisible toplevel and waited for
  focus no shell gives it, for ever, so Claude Code's ctrl+v hung on
  "Pasting..." (#14). Every client may bind them, as on sway, niri and cosmic:
  everything on this socket is the shell's own tenant.
  `Event::SelectionChanged { selection: Selection }` says a tenant copied or
  cleared the clipboard or the primary selection, over its data device or
  data control, once per set; a shell can show a clipboard indicator from it.
- A toplevel's `xdg_surface.set_window_geometry` is honoured: the texture is
  the window alone, `Tenant::size` its size, and the pointer is handed over
  shifted by its offset, so a click lands where it was aimed. GTK draws every
  window's shadow into a buffer bigger than the configure and says where the
  window is in it this way; Ghostty, asked for 1280x800, was drawn 1320x840
  with its shadow squeezed into the pane. A popup of such a window is placed
  against the window, as before.
- The `org_kde_kwin_server_decoration_manager` global, answering server-side
  to every request as `zxdg_decoration_manager_v1` already did. GTK4 has no
  xdg-decoration, so it is the only way a GTK app asks not to draw its own
  title bar: Ghostty, offered it, draws none.
- `xdg_popup`: `Glasspane::popups`, `popup`, `Popup` (id, parent, root,
  parent-relative position, size, texture, generation), and the
  `Event::Popup*` family. A popup is hosted like a toplevel — own id, own
  stable texture — and never appears in `tenants()`.
- The positioner is resolved against the root tenant's own rectangle, through
  smithay's `get_unconstrained_geometry`, so a popup near an edge flips or
  slides rather than running off the pane.
- `xdg_popup.grab` is honoured: a pointer button pressed outside a grabbing
  popup's chain sends `popup_done` and is swallowed. `Glasspane::dismiss_popup`
  and `dismiss_popups_of` do the same without a click.
- `xdg_popup.reposition` is answered, and the popup moves.
- `input::Target` and the `*_at` input entry points, for aiming pointer and
  keyboard at a popup in its own logical pixels. The `TenantId` entry points
  are unchanged.
- `Error::NoSuchPopup`.
- Primary selection: the `zwp_primary_selection_device_manager_v1` global,
  offered to whichever tenant has the keyboard, as the clipboard already was.
  Select in one tenant and middle-click in another and the text crosses.
- `Glasspane::set_scale`: ask a tenant, and its popups, to draw at a scale,
  for a shell that draws it larger than its logical size. Sent as
  `wp_fractional_scale_v1.preferred_scale` and, rounded up, as
  `wl_surface.preferred_buffer_scale`; the `wp_fractional_scale_manager_v1`
  and `wp_viewporter` globals are offered and `wl_compositor` is version 6
  for it. `Error::BadScale` for a scale that is not a number above zero.
- `Tenant::buffer_size`, `Tenant::scale` and `Popup::buffer_size`.
- A `wp_viewport` source rectangle is honoured: the texture is that part of
  the buffer. Chromium, offered `wp_viewporter`, keeps a bigger buffer when a
  window shrinks and crops it, and without this was drawn whole and squeezed.
- `Glasspane::tick_where`: answer the frame callbacks of the tenants a
  predicate picks and hold the rest, so a shell can pace panes nobody sees
  (a held callback is answered the tick its tenant is next picked). A popup's
  callbacks count as its root tenant's. `tick` is `tick_where` picking all.
- `Tenant::callbacks_sent`: the frame callbacks answered for a tenant and its
  popups.
- `ABGR8888` and `XBGR8888` dma-bufs are accepted, and drawn into the
  tenant's `Bgra8Unorm` texture by a one-triangle pass rather than copied, so
  the texture format stays one for every tenant. Android's gralloc allocates
  nothing else, and Waydroid's hwcomposer was disconnected with
  `invalid_format` on its first frame, over and over. `wl_shm` is unchanged.
- `Glasspane::bridge_clipboard`: bridge the clipboard between the desktop
  and the tenants, for a shell that is itself a Wayland client of the
  desktop. Handed the shell window's display handle
  (`raw_window_handle::HasDisplayHandle`, a Wayland one), glasspane opens
  its own event queue on that connection and its own `wl_data_device` on
  the window's seat, so the desktop sees the window copying and pasting, and
  needs no extra protocol (GNOME has no data-control). Both directions are
  lazy: the desktop's offer is set as the tenants' selection, a tenant's
  copy becomes the window's selection (on the window's next focus, if it is
  copied while the window has none), and a paste is a pipe passed through
  untouched. Only the clipboard; the primary selection stays between
  tenants. Headless, nothing calls it and nothing changes.
- `Error::Clipboard`, for a display handle that is not a Wayland one.

### Changed

- The pointer enters the frontmost subsurface under it, in that surface's own
  pixels, instead of always the toplevel's root surface. Chromium's camera and
  microphone prompt is a subsurface: it was drawn, but every click on it went
  to the page beneath in a downstream shell. The shell still aims at the
  tenant; which surface of its tree hears the pointer is settled here.
- The focused tenant is told it is focused: `xdg_toplevel` carries the
  `activated` state, and keeps it while one of its own popups has the
  keyboard. A browser only offers a menu to a window it believes is active.
- Every surface is sent `wl_surface.enter` for the one output when it is
  mapped, toplevel or popup. A client with no `enter` has to guess its scale.
- Every toplevel is configured tiled on all four edges, so it takes the size
  it is given. A floating foot rounded its size down to whole cells, and on a
  scale change kept its grid and resized itself around the new font.
- `Tenant::size`, `Popup::size`, popup positions and every input coordinate
  are **logical** pixels: the configured size, and what `wl_pointer` speaks.
  At scale 1 nothing moves. Above it the texture is larger than the size, by
  the scale; sample it by UV and hit-test by `size`.
- `Event::Resized` and `Event::PopupResized` fire when the logical size or
  the buffer's moves, so a repaint at a new scale is announced with the same
  `size`. Their fields are unchanged.
- `zwp_linux_dmabuf_v1` is advertised with default feedback naming the
  adapter's render node as its main device (`wgpu_dmabuf::device::render_node`),
  so the global is v4 and up. Mesa's EGL takes its GPU from that event and
  nowhere else: on the v3 global, Ghostty rendered on llvmpipe at well over a
  core. A v3 client is offered the same pairs as before. An adapter with no
  render node (a software one) keeps the v3 global, and so does one whose
  render node query fails: that is logged as a warning, not returned.
  `Glasspane::dmabuf_main_device` reads `None` for both, since
  `advertises_dmabuf` alone reads true either way.

## [0.1.0] - 2026-09-14

First release. A Wayland compositor whose only output is textures.

### Added

- `Glasspane::new(device, queue, caps)` — a compositor on a private socket,
  borrowing the caller's `wgpu::Device`; `dispatch`, `tick`, `tenants`,
  `events`, `configure`, `close`, `spawn`.
- `Tenant`: id, pid, title, app_id, size, a stable `wgpu::Texture` and a
  commit generation.
- Buffer import for `wl_shm` and for single-plane `ARGB8888`/`XRGB8888`
  dma-buf, the latter through `wgpu-dmabuf`, with an import-once registry
  keyed by `wl_buffer` identity.
- Explicit acquire fencing: every dma-buf commit exports a `sync_file` from
  the buffer and waits on it before the blit that reads it. A device that
  cannot import such a fence is refused at construction unless
  `Caps::allow_unfenced_dmabuf` says otherwise.
- Input injection in tenant-local buffer pixels: pointer enter/motion/leave,
  button, axis, keyboard focus and keys in evdev codes.
- `tenant::browser::chromium(url, profile_dir)` — the argv and environment
  that make a Chromium a tenant, plus a free CDP port.
- `examples/spawn_foot.rs`: a terminal, headless, to a PNG.

[0.3.0]: https://github.com/oneilltomhq/glasspane/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/oneilltomhq/glasspane/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/oneilltomhq/glasspane/releases/tag/v0.1.0
