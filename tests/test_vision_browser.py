"""Passive camera preview. Browser requests never reach the robot."""

import pytest
import test_map_gestures
from test_map_gestures import pw, robot_page

vision_browser = test_map_gestures.browser


def vision_page(browser, mobile=False):
    page, commands, *_ = robot_page(browser, mobile=mobile)
    if mobile:
        page.set_viewport_size({"width": 320, "height": 720})
    frame = page.evaluate("""() => {
        const c = document.createElement('canvas'), ctx = c.getContext('2d');
        c.width = 64; c.height = 48;
        ctx.fillStyle = '#aaa'; ctx.fillRect(0, 0, 64, 48);
        const image = c.toDataURL('image/jpeg');
        c.width = 32; c.height = 24;
        ctx.fillStyle = '#ff5b6899'; ctx.fillRect(0, 0, 8, 24);
        return {image, mask: c.toDataURL('image/png')};
    }""")
    frame.update(
        ok=True,
        source="camera",
        model="unit-test",
        inference_ms=24.6,
        age_ms=12,
        classes={"obstacle": 0.25, "carpet": 0, "floor": 0.745, "unknown": 0.005},
    )
    return page, commands, frame


@pytest.mark.parametrize("mobile", [False, True])
def test_camera_and_explicit_examples_are_passive(vision_browser, mobile):
    page, commands, frame = vision_page(vision_browser, mobile)
    urls = []

    def handle(route):
        assert route.request.method == "GET"
        urls.append(route.request.url)
        demo = "?source=simulation" in urls[-1]
        route.fulfill(json={**frame, "source": "simulation" if demo else "camera"})

    page.route("**/api/vision*", handle)
    assert not urls
    page.click("#openVision")
    pw.expect(page.locator("#visionBadge")).to_have_text("Передняя камера")
    assert urls[0] == "http://robot.test/api/vision"
    pw.expect(page.locator("#visionLegend [data-key=obstacle]")).to_have_text("25%")
    pw.expect(page.locator("#visionLegend [data-key=unknown]")).to_have_text("<1%")
    pw.expect(page.locator("#visionTime")).to_have_text("Анализ · 25 мс")
    pw.expect(page.locator("#map")).to_be_hidden()
    layers = page.locator("#visionFrame img")
    pw.expect(layers).to_have_count(2)
    assert layers.first.bounding_box() == layers.last.bounding_box()
    page.click("#showMask")
    pw.expect(layers.first).to_be_visible()
    pw.expect(layers.last).to_be_hidden()
    page.click("#showMask")
    pw.expect(layers.last).to_be_visible()
    page.click("#visionDemo")
    for step, i in enumerate([0, 1, 2, 0]):
        if step:
            page.click("#nextVision")
        pw.expect(page.locator("#visionBadge")).to_have_text(
            f"Пример из симулятора · {i + 1} / 3"
        )
        assert urls[-1].endswith(f"/api/vision?source=simulation&sample={i}")
    assert page.locator("#visionPanel").evaluate(
        "p => p.scrollWidth <= p.clientWidth + 1 && p.getBoundingClientRect().right <= innerWidth"
    )
    pw.expect(page.locator("#stop")).to_be_enabled()
    assert page.locator("#stop").evaluate(
        "el => el.getBoundingClientRect().bottom <= innerHeight"
    )
    page.keyboard.press("Escape")
    pw.expect(page.locator("#visionPanel")).to_be_hidden()
    pw.expect(page.locator("#map")).to_be_visible()
    assert not commands
    page.close()


def test_dark_frame_shows_original_and_recovers_without_interaction(vision_browser):
    page, commands, frame = vision_page(vision_browser, mobile=True)
    dark = {
        **frame,
        "image": page.evaluate("""() => {
            const c = document.createElement('canvas');
            c.width = 64; c.height = 48;
            return c.toDataURL('image/jpeg');
        }"""),
        "dark": True,
        "warning": "Слишком темно. Нужен свет перед камерой",
        "inference_ms": None,
        "classes": None,
        "mask": None,
    }
    sequence = iter([frame, dark])
    page.route("**/api/vision", lambda r: r.fulfill(json=next(sequence, frame)))
    page.click("#openVision")
    layers = page.locator("#visionFrame img")
    pw.expect(layers).to_have_count(2)
    message = page.locator("#visionMessage")
    pw.expect(message).to_have_text(dark["warning"])
    pw.expect(message).to_be_visible()
    pw.expect(layers).to_have_count(1)
    pw.expect(layers.first).to_have_attribute("src", dark["image"])
    pw.expect(page.locator("#showMask")).to_be_disabled()
    for selector in ("#visionTime", "#visionLegend"):
        pw.expect(page.locator(selector)).to_be_hidden()
    pw.expect(layers).to_have_count(2)
    pw.expect(layers.last).to_be_visible()
    pw.expect(layers.last).to_have_attribute("src", frame["mask"])
    pw.expect(message).to_be_hidden()
    pw.expect(page.locator("#showMask")).to_be_enabled()
    for selector in ("#visionTime", "#visionLegend"):
        pw.expect(page.locator(selector)).to_be_visible()
    assert not commands
    page.close()


def test_camera_clears_old_frames_and_never_switches_to_demo(vision_browser):
    page, commands, frame = vision_page(vision_browser)
    calls = []

    def handle(route):
        calls.append(route.request.url)
        if len(calls) == 1:
            route.fulfill(json=frame)
        elif len(calls) == 2:
            route.fulfill(json={**frame, "age_ms": 4000})
        else:
            route.fulfill(status=503, json={"ok": False, "error": "Камера отключена"})

    page.route("**/api/vision*", handle)
    page.click("#openVision")
    pw.expect(page.locator("#visionFrame img")).to_have_count(2)
    pw.expect(page.locator("#visionMessage")).to_contain_text("устарел")
    pw.expect(page.locator("#visionFrame img")).to_have_count(0)
    pw.expect(page.locator("#visionLegend")).to_be_hidden()
    page.click("#visionCamera")
    pw.expect(page.locator("#visionMessage")).to_have_text("Камера отключена")
    page.click("#closeVision")
    count = len(calls)
    page.wait_for_timeout(2700)
    assert len(calls) == count and all(url.endswith("/api/vision") for url in calls)
    assert not commands
    page.close()


def test_slow_camera_cannot_overwrite_example_or_issue_overlapping_requests(
    vision_browser,
):
    page, commands, frame = vision_page(vision_browser)
    blocked = []

    def handle(route):
        if not blocked:
            route.fulfill(json={**frame, "age_ms": 1500})
        blocked.append(route)

    page.route("**/api/vision", handle)
    page.route(
        "**/api/vision?source=simulation&sample=0",
        lambda r: r.fulfill(json={**frame, "source": "simulation"}),
    )
    page.click("#openVision")
    pw.expect(page.locator("#visionFrame img")).to_have_count(2)
    pw.expect(page.locator("#visionMessage")).to_contain_text("устарел")
    pw.expect(page.locator("#visionFrame img")).to_have_count(0)
    page.wait_for_timeout(700)
    assert len(blocked) == 2
    page.click("#visionDemo")
    pw.expect(page.locator("#visionBadge")).to_contain_text("симулятора")
    blocked[1].fulfill(json=frame)
    pw.expect(page.locator("#visionBadge")).to_contain_text("симулятора")
    page.click("#visionCamera")
    page.click('[data-tab="edit"]')
    pw.expect(page.locator("#map")).to_be_visible()
    assert not commands
    page.close()
