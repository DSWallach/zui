use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, Bounds, ContentMask, Context, Element, ElementId,
    Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement, LayoutId, PaintIndex,
    Pixels, PrepaintStateIndex, Render, RenderOnce, Style, StyleRefinement, TextStyle, WeakEntity,
};
use crate::{Empty, Window};
use anyhow::Result;
use collections::{FxHashMap, FxHashSet};
use refineable::Refineable;
use std::mem;
use std::{any::TypeId, fmt, ops::Range};

/// Counters for the isolated cached-prepaint probe, in first-failed-check order.
#[derive(Debug, Default)]
pub struct CachedPrepaintProbe {
    pub layout_render: u32,
    pub missing_state: u32,
    pub origin_only: u32,
    pub size_only: u32,
    pub origin_and_size: u32,
    pub origin_shift_frames: u32,
    pub multi_row_origin_shift_frames: u32,
    pub max_shifted_rows_in_frame: usize,
    pub first_observed_draw: Option<u32>,
    pub first_observed_rows: Vec<CachedRowOriginSample>,
    pub first_affected_draw: Option<u32>,
    pub first_shifted_rows: Vec<CachedRowOriginSample>,
    pub first_draw_geometry: Vec<CachedSidebarDrawGeometry>,
    pub first_affected_geometry: Option<CachedSidebarDrawGeometry>,
    pub content_mask: u32,
    pub text_style: u32,
    pub dirty: u32,
    pub refreshing: u32,
    pub unpainted: u32,
    pub prepaint_range: u32,
    pub paint_range: u32,
    pub reused: u32,
}

/// Geometry recorded for a retained sidebar row, in window pixels.
#[derive(Clone, Copy, Debug)]
pub struct CachedRowOriginSample {
    pub entity: EntityId,
    pub delta: crate::Point<Pixels>,
    pub slot: Option<CachedRowSlotSample>,
}

/// Geometry sampled from the sidebar slot before its child prepaints.
#[derive(Clone, Copy, Debug)]
pub struct CachedRowSlotSample {
    pub origin: crate::Point<Pixels>,
    pub scroll_origin: crate::Point<Pixels>,
    pub scroll_offset: crate::Point<Pixels>,
}

/// Layout observations for one sidebar probe draw.
#[derive(Clone, Copy, Debug, Default)]
pub struct CachedSidebarDrawGeometry {
    pub draw: u32,
    pub entrance_inset: Option<Pixels>,
    pub ready_content_y: Option<Pixels>,
    pub filter_control_y: Option<Pixels>,
    pub viewport_y: Option<Pixels>,
}

/// Add a layout observation while the isolated probe is active.
pub fn sample_cached_sidebar_geometry(sample: impl FnOnce(&mut CachedSidebarDrawGeometry)) {
    PREPAINT_PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut() {
            sample(&mut probe.geometry);
        }
    });
}

const MAX_ROW_SAMPLES: usize = 32;

thread_local! {
    static PREPAINT_PROBE: std::cell::RefCell<Option<ActivePrepaintProbe>> =
        const { std::cell::RefCell::new(None) };
}

struct ActivePrepaintProbe {
    entities: FxHashSet<EntityId>,
    counts: CachedPrepaintProbe,
    shifted_this_frame: FxHashSet<EntityId>,
    draw: u32,
    slots: FxHashMap<EntityId, CachedRowSlotSample>,
    geometry: CachedSidebarDrawGeometry,
}

impl ActivePrepaintProbe {
    fn finish_geometry(&mut self) {
        if self.geometry.entrance_inset.is_none() {
            return;
        }
        if self.counts.first_draw_geometry.len() < 8 {
            self.counts.first_draw_geometry.push(self.geometry);
        }
        if self.counts.first_affected_draw == Some(self.draw) {
            self.counts.first_affected_geometry = Some(self.geometry);
        }
    }

    fn sample_origin(
        &mut self,
        entity: EntityId,
        delta: crate::Point<Pixels>,
        origin_changed: bool,
    ) {
        let sample = CachedRowOriginSample {
            entity,
            delta,
            slot: self.slots.get(&entity).copied(),
        };
        let first_draw = *self.counts.first_observed_draw.get_or_insert(self.draw);
        if self.draw == first_draw && self.counts.first_observed_rows.len() < MAX_ROW_SAMPLES {
            self.counts.first_observed_rows.push(sample);
        }
        if origin_changed {
            let first_shift = *self.counts.first_affected_draw.get_or_insert(self.draw);
            if self.draw == first_shift && self.counts.first_shifted_rows.len() < MAX_ROW_SAMPLES {
                self.counts.first_shifted_rows.push(sample);
            }
        }
    }
}

/// Associate a tracked entity's slot geometry with its current draw.
pub fn sample_cached_prepaint_slot(entity: EntityId, slot: CachedRowSlotSample) {
    PREPAINT_PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut()
            && probe.entities.contains(&entity)
        {
            probe.slots.insert(entity, slot);
            probe.geometry.viewport_y = Some(slot.scroll_origin.y);
        }
    });
}

pub(crate) fn start_cached_prepaint_probe_frame() {
    PREPAINT_PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut() {
            probe.finish_geometry();
            probe.shifted_this_frame.clear();
            probe.slots.clear();
            probe.draw = probe.draw.saturating_add(1);
            probe.geometry = CachedSidebarDrawGeometry {
                draw: probe.draw,
                ..Default::default()
            };
        }
    });
}

/// Start counting decisions for the supplied existing entities on this thread.
pub fn start_cached_prepaint_probe(entities: impl IntoIterator<Item = EntityId>) {
    PREPAINT_PROBE.with(|probe| {
        *probe.borrow_mut() = Some(ActivePrepaintProbe {
            entities: entities.into_iter().collect(),
            counts: CachedPrepaintProbe::default(),
            shifted_this_frame: FxHashSet::default(),
            draw: 0,
            slots: FxHashMap::default(),
            geometry: CachedSidebarDrawGeometry::default(),
        });
    });
}

/// Stop counting and take the aggregated decisions.
pub fn finish_cached_prepaint_probe() -> Option<CachedPrepaintProbe> {
    PREPAINT_PROBE.with(|probe| {
        probe.borrow_mut().take().map(|mut probe| {
            probe.finish_geometry();
            probe.counts
        })
    })
}

fn count_cached_prepaint(
    entity: EntityId,
    counter: impl FnOnce(&mut ActivePrepaintProbe) -> &mut u32,
) {
    PREPAINT_PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut()
            && probe.entities.contains(&entity)
        {
            let count = counter(probe);
            *count = count.saturating_add(1);
        }
    });
}

/// A dynamically-typed view handle that can be downcast to a specific `Entity<V>`.
///
/// This is the type-erased counterpart to [`ViewElement`]: it holds an entity plus
/// a function pointer to its render, and is itself a [`View`], so embedding it as an
/// element goes through the same [`ViewElement`] machinery as any other view.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
        }
    }
}

impl AnyView {
    /// Embed this view as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is recycled from the previous frame unless
    /// [Context::notify] was called on the backing entity since it was rendered
    /// (or [Window::refresh] is called, which ignores caching).
    pub fn cached(self, style: StyleRefinement) -> ViewElement<AnyView> {
        ViewElement::new(self).cached(style)
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// The [`EntityId`] of this view.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

/// `AnyView` is the type-erased [`View`]: its `render` is a function pointer rather
/// than a concrete type, but it participates in the reactive graph exactly like any
/// other view via [`ViewElement`].
impl View for AnyView {
    fn entity_id(&self) -> Option<EntityId> {
        Some(self.entity.entity_id())
    }

    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        (self.render)(&self, window, cx)
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = ViewElement<Entity<V>>;

    fn into_element(self) -> Self::Element {
        ViewElement::new(self)
    }
}

impl IntoElement for AnyView {
    type Element = ViewElement<AnyView>;

    fn into_element(self) -> Self::Element {
        ViewElement::new(self)
    }
}

/// A weak, dynamically-typed view handle.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
}

impl AnyWeakView {
    /// Upgrade to a strong `AnyView` handle, if the view is still alive.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        // Record the view's Render type name so the accessibility debug dump can
        // attribute nodes to the view that produced them.
        #[cfg(debug_assertions)]
        window
            .a11y
            .view_type_names
            .insert(view.entity_id(), std::any::type_name::<V>());
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A renderable that participates in GPUI's reactive graph — the unifying model
/// behind [`Render`] and [`RenderOnce`].
///
/// When `entity_id()` returns `Some`, that id becomes the view's identity: it gets
/// a unique element-id space (so internal `use_state` / `.id(..)` never collide
/// across siblings) and `cx.notify()` on that entity re-renders only this view's
/// subtree. `None` behaves like a stateless component.
///
/// You rarely implement `View` directly. `Entity<T: Render>` and any `T: RenderOnce`
/// get a blanket impl below; implement it by hand only when a component needs both
/// parent-supplied props *and* a backing entity for identity.
pub trait View: 'static + Sized {
    /// This view's identity, if it has one. A view typically holds the backing
    /// entity as a field and returns its [`EntityId`] here.
    ///
    /// The id becomes this view's [`ElementId`], so two views keyed on the same
    /// entity must not be rendered at the same position in the element tree
    /// (e.g. as siblings under the same parent): their internal element state
    /// (`use_state`, scroll offsets, etc.) would silently collide. Nesting is
    /// fine — the id is scoped by the parent path.
    fn entity_id(&self) -> Option<EntityId>;

    /// Render this view into an element tree, consuming `self`.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

/// A stateless component (`RenderOnce`) is a `View` with no identity.
impl<T: RenderOnce> View for T {
    fn entity_id(&self) -> Option<EntityId> {
        None
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        RenderOnce::render(self, window, cx)
    }
}

/// An entity that renders itself (`Render`) is a `View` keyed on its own id.
impl<T: Render> View for Entity<T> {
    fn entity_id(&self) -> Option<EntityId> {
        Some(Entity::entity_id(self))
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.update(cx, |this, cx| {
            Render::render(this, window, cx).into_any_element()
        })
    }
}

impl<T: Render> Entity<T> {
    /// Embed this entity as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is reused until the entity is notified (or the
    /// cached bounds / text style change). Caching requires a definite size:
    /// a cached view is laid out from `style` and is *not* measured from its
    /// contents. Use [`ViewElement::new`] (or `.child(entity)`) for the
    /// uncached case.
    #[track_caller]
    pub fn cached(self, style: StyleRefinement) -> ViewElement<Entity<T>> {
        ViewElement::new(self).cached(style)
    }
}

/// The element type for [`View`] implementations. Wraps a `View` and hooks it
/// into layout, prepaint, and paint. Constructed via [`ViewElement::new`].
#[doc(hidden)]
pub struct ViewElement<V: View> {
    view: Option<V>,
    entity_id: Option<EntityId>,
    cached_style: Option<StyleRefinement>,
    #[cfg(debug_assertions)]
    source: &'static core::panic::Location<'static>,
}

impl<V: View> ViewElement<V> {
    /// Wrap a [`View`] as an element.
    #[track_caller]
    pub fn new(view: V) -> Self {
        let entity_id = view.entity_id();
        ViewElement {
            entity_id,
            cached_style: None,
            view: Some(view),
            #[cfg(debug_assertions)]
            source: core::panic::Location::caller(),
        }
    }

    /// Enable caching of this view's rendered subtree, laid out at `style`.
    /// The composer supplies the layout style because caching skips rendering
    /// the contents to measure them.
    ///
    /// Crate-private on purpose: caching is only sound for entity-backed views,
    /// where [`Context::notify`] is the contract that busts the cache. A stateless
    /// view has no such contract, so a frozen subtree could never be invalidated.
    /// Reach this through [`Entity::cached`] or [`AnyView::cached`], which are
    /// entity-backed by construction.
    pub(crate) fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style);
        self
    }
}

impl<V: View> IntoElement for ViewElement<V> {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

struct ViewElementState {
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    /// Whether `paint_range` describes the most recent frame's paint output. A frame that
    /// prepaints this view without painting it (for example under `Visibility::Hidden`)
    /// leaves this false, because the range then points into an older frame's buffers.
    /// A view that stays unpainted therefore renders fresh on every frame.
    painted: bool,
    cache_key: ViewElementCacheKey,
    accessed_entities: FxHashSet<EntityId>,
}

struct ViewElementCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
}

impl<V: View> Element for ViewElement<V> {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        self.entity_id.map(ElementId::View)
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        #[cfg(debug_assertions)]
        return Some(self.source);

        #[cfg(not(debug_assertions))]
        return None;
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path: create a reactive boundary.
            window.with_rendered_view(entity_id, |window| {
                let caching_disabled = window.is_inspector_picking(cx);
                match self.cached_style.as_ref() {
                    Some(style) if !caching_disabled => {
                        let mut root_style = Style::default();
                        root_style.refine(style);
                        let layout_id = window.request_layout(root_style, None, cx);
                        (layout_id, None)
                    }
                    _ => {
                        let mut element = self
                            .view
                            .take()
                            .unwrap()
                            .render(window, cx)
                            .into_any_element();
                        let layout_id = element.request_layout(window, cx);
                        (layout_id, Some(element))
                    }
                }
            })
        } else {
            // Stateless path: isolate subtree via type name (no entity identity).
            window.with_id(
                ElementId::Name(std::any::type_name::<V>().into()),
                |window| {
                    let mut element = self
                        .view
                        .take()
                        .unwrap()
                        .render(window, cx)
                        .into_any_element();
                    let layout_id = element.request_layout(window, cx);
                    (layout_id, Some(element))
                },
            )
        }
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            window.set_view_id(entity_id);
            window.with_rendered_view(entity_id, |window| {
                if let Some(mut element) = element.take() {
                    count_cached_prepaint(entity_id, |probe| &mut probe.counts.layout_render);
                    element.prepaint(window, cx);
                    return Some(element);
                }

                window.with_element_state::<ViewElementState, _>(
                    global_id.unwrap(),
                    |element_state, window| {
                        let content_mask = window.content_mask();
                        let text_style = window.text_style();

                        count_cached_prepaint(entity_id, |probe| {
                            if let Some(state) = element_state.as_ref() {
                                probe.sample_origin(
                                    entity_id,
                                    bounds.origin - state.cache_key.bounds.origin,
                                    bounds.origin != state.cache_key.bounds.origin,
                                );
                            }
                            match element_state.as_ref() {
                                None => &mut probe.counts.missing_state,
                                Some(state) if state.cache_key.bounds != bounds => {
                                    let origin_changed = state.cache_key.bounds.origin != bounds.origin;
                                    let size_changed = state.cache_key.bounds.size != bounds.size;
                                    if origin_changed && probe.shifted_this_frame.insert(entity_id) {
                                        let shifted = probe.shifted_this_frame.len();
                                        let counts = &mut probe.counts;
                                        if shifted == 1 {
                                            counts.origin_shift_frames = counts.origin_shift_frames.saturating_add(1);
                                        }
                                        if shifted == 2 {
                                            counts.multi_row_origin_shift_frames =
                                                counts.multi_row_origin_shift_frames.saturating_add(1);
                                        }
                                        counts.max_shifted_rows_in_frame =
                                            counts.max_shifted_rows_in_frame.max(shifted);
                                    }
                                    match (origin_changed, size_changed) {
                                        (true, true) => &mut probe.counts.origin_and_size,
                                        (true, false) => &mut probe.counts.origin_only,
                                        (false, _) => &mut probe.counts.size_only,
                                    }
                                }
                                Some(state) if state.cache_key.content_mask != content_mask => {
                                    &mut probe.counts.content_mask
                                }
                                Some(state) if state.cache_key.text_style != text_style => {
                                    &mut probe.counts.text_style
                                }
                                Some(_) if window.dirty_views.contains(&entity_id) => &mut probe.counts.dirty,
                                Some(_) if window.refreshing => &mut probe.counts.refreshing,
                                Some(state) if !state.painted => &mut probe.counts.unpainted,
                                Some(state) if !window.prepaint_range_fits(&state.prepaint_range) => {
                                    &mut probe.counts.prepaint_range
                                }
                                Some(state) if !window.paint_range_fits(&state.paint_range) => {
                                    &mut probe.counts.paint_range
                                }
                                Some(_) => &mut probe.counts.reused,
                            }
                        });

                        if let Some(mut element_state) = element_state
                            && element_state.cache_key.bounds == bounds
                            && element_state.cache_key.content_mask == content_mask
                            && element_state.cache_key.text_style == text_style
                            && !window.dirty_views.contains(&entity_id)
                            && !window.refreshing
                            && element_state.painted
                            && window.prepaint_range_fits(&element_state.prepaint_range)
                            && window.paint_range_fits(&element_state.paint_range)
                        {
                            let prepaint_start = window.prepaint_index();
                            window.reuse_prepaint(element_state.prepaint_range.clone());
                            cx.entities
                                .extend_accessed(&element_state.accessed_entities);
                            let prepaint_end = window.prepaint_index();
                            element_state.prepaint_range = prepaint_start..prepaint_end;
                            element_state.painted = false;

                            return (None, element_state);
                        }

                        let refreshing = mem::replace(&mut window.refreshing, true);
                        let prepaint_start = window.prepaint_index();
                        let (mut element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                            let mut element = self
                                .view
                                .take()
                                .unwrap()
                                .render(window, cx)
                                .into_any_element();
                            element.layout_as_root(bounds.size.into(), window, cx);
                            element.prepaint_at(bounds.origin, window, cx);
                            element
                        });

                        let prepaint_end = window.prepaint_index();
                        window.refreshing = refreshing;

                        (
                            Some(element),
                            ViewElementState {
                                accessed_entities,
                                prepaint_range: prepaint_start..prepaint_end,
                                paint_range: PaintIndex::default()..PaintIndex::default(),
                                painted: false,
                                cache_key: ViewElementCacheKey {
                                    bounds,
                                    content_mask,
                                    text_style,
                                },
                            },
                        )
                    },
                )
            })
        } else {
            // Stateless path: just prepaint the element.
            window.with_id(
                ElementId::Name(std::any::type_name::<V>().into()),
                |window| {
                    element.as_mut().unwrap().prepaint(window, cx);
                },
            );
            Some(element.take().unwrap())
        }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            window.with_rendered_view(entity_id, |window| {
                let caching_disabled = window.is_inspector_picking(cx);
                if self.cached_style.is_some() && !caching_disabled {
                    window.with_element_state::<ViewElementState, _>(
                        global_id.unwrap(),
                        |element_state, window| {
                            let mut element_state = element_state.unwrap();

                            let paint_start = window.paint_index();
                            let mut painted = true;

                            if let Some(element) = element {
                                let refreshing = mem::replace(&mut window.refreshing, true);
                                element.paint(window, cx);
                                window.refreshing = refreshing;
                            } else if !window.reuse_paint(element_state.paint_range.clone()) {
                                // Nothing was replayed. The window schedules a refresh after
                                // this draw, so the next frame renders this view fresh.
                                painted = false;
                            }

                            let paint_end = window.paint_index();
                            element_state.paint_range = paint_start..paint_end;
                            element_state.painted = painted;

                            ((), element_state)
                        },
                    )
                } else {
                    element.as_mut().unwrap().paint(window, cx);
                }
            });
        } else {
            // Stateless path: just paint the element.
            window.with_id(
                ElementId::Name(std::any::type_name::<V>().into()),
                |window| {
                    element.as_mut().unwrap().paint(window, cx);
                },
            );
        }
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        AppContext as _, Context, Entity, IntoElement, ParentElement, Render, StyleRefinement,
        Styled, TestAppContext, Window, div, px,
    };
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    static CHILD_RENDERS: AtomicUsize = AtomicUsize::new(0);

    struct Child;

    impl Render for Child {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            CHILD_RENDERS.fetch_add(1, SeqCst);
            div().child("child text")
        }
    }

    struct Parent {
        child: Entity<Child>,
        sibling: Entity<Child>,
        invisible: bool,
    }

    impl Render for Parent {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let style = StyleRefinement::default().h(px(20.0)).w(px(200.0));
            let mut wrapper = div().child(self.child.clone().cached(style.clone()));
            if self.invisible {
                wrapper = wrapper.invisible();
            }
            div()
                .flex()
                .flex_col()
                .child(self.sibling.clone().cached(style))
                .child(wrapper)
        }
    }

    fn draw_twice(vcx: &mut crate::VisualTestContext) {
        vcx.update(|window, cx| window.draw(cx).clear());
        vcx.update(|window, cx| window.draw(cx).clear());
    }

    #[crate::test]
    fn view_prepainted_without_paint_renders_fresh_before_reuse(cx: &mut TestAppContext) {
        let (parent, vcx) = cx.add_window_view(|_, cx| Parent {
            child: cx.new(|_| Child),
            sibling: cx.new(|_| Child),
            invisible: false,
        });
        draw_twice(vcx);

        // Prepaint without paint: the cached range now points at an older frame.
        parent.update(vcx, |parent, cx| {
            parent.invisible = true;
            cx.notify();
        });
        draw_twice(vcx);
        draw_twice(vcx);

        parent.update(vcx, |parent, cx| {
            parent.invisible = false;
            cx.notify();
        });
        let renders_before = CHILD_RENDERS.load(SeqCst);
        draw_twice(vcx);
        draw_twice(vcx);
        assert!(
            CHILD_RENDERS.load(SeqCst) > renders_before,
            "a view that was not painted last frame must render fresh, not replay stale ranges"
        );
    }
}
