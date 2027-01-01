"""Playwright tests with a simulated map. All requests stay inside the test."""

import math
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pw = pytest.importorskip("playwright.sync_api")
HTML = Path(__file__).resolve().parents[1] / "src/ecu/home.html"
QUICK_URL = "http://robot.test/api/quick-actions"


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        if not chrome and not Path(p.chromium.executable_path).exists():
            pytest.skip("Install a Chromium browser to test map gestures")
        b = p.chromium.launch(executable_path=chrome)
        yield b
        b.close()


def robot_page(browser, mobile=False, quick_state=None, settings=None):
    page = browser.new_page(
        viewport={"width": 393 if mobile else 1200, "height": 840},
        is_mobile=mobile,
        has_touch=mobile,
        device_scale_factor=2 if mobile else 1,
    )
    page.set_default_timeout(3000)
    commands = []
    if quick_state is None:
        quick_state = {"quick_actions": None}
    if settings is None:
        settings = {"sounds": True, "light": {"auto": False}, "auto_shutdown": True}
    state = {
        "mode": "idle",
        "speed": [0, 0],
        "pose": [1, 1, 0],
        "shutdown_in": None,
        "shutdown_id": None,
        "scan": [[0.35, 0]],
        "scan_age": 0.1,
        "manual_limits": [0.5, 1.6],
        "plan": [],
        "events": [],
        "items": [
            {"kind": "point", "name": "Кухня", "points": [[1, 2]], "yaw": 0.73},
            {
                "kind": "zone",
                "name": "ковёр",
                "points": [[-1, -1], [0.2, -1], [0.2, 0.5], [-1, 0.5]],
                "yaw": 0,
            },
        ],
        "map": {"w": 100, "h": 100, "r": 0.05, "origin": [-2.5, -2.5], "revision": ""},
    }

    def route(r):
        if r.request.url == "http://robot.test/":
            r.fulfill(path=HTML, content_type="text/html; charset=utf-8")
        elif r.request.url.startswith("http://robot.test/api/preview?"):
            assert r.request.method == "GET"
            params = parse_qs(urlsplit(r.request.url).query)
            r.fulfill(
                json={
                    "path": [
                        [1, 1],
                        [1, 0],
                        [float(params["x"][0]), float(params["y"][0])],
                    ]
                }
            )
        elif r.request.url == QUICK_URL:
            assert r.request.method == "POST"
            body = r.request.post_data_json
            current = quick_state["quick_actions"]
            if set(body) == {"initial"}:
                if current is None:
                    quick_state["quick_actions"] = body["initial"]
            else:
                assert set(body) == {"slot", "action"}
                slots = current.copy() if current is not None else [None] * 8
                slots[body["slot"]] = body["action"]
                quick_state["quick_actions"] = slots
            r.fulfill(json=quick_state)
        elif r.request.url != "http://robot.test/api/home":
            r.abort()
        elif r.request.method == "POST":
            body = r.request.post_data_json
            commands.append(body)
            op = body["op"]
            if op == "edit":
                state["items"] = body["items"]
            if op in ("lamp", "light"):
                key = "auto" if op == "light" else "on"
                settings["light"][key] = body[key]
                return r.fulfill(json=settings["light"])
            if op == "cancel_shutdown":
                if not body.get("id") or body["id"] != settings.get("shutdown_id"):
                    return r.fulfill(status=409, json={"detail": "Отсчёт уже изменился"})
                settings.update(shutdown_in=None, shutdown_id=None)
                return r.fulfill(json={"ok": True})
            if op in ("sounds", "auto_shutdown"):
                settings[op] = body["on"]
                return r.fulfill(json={"on": body["on"]})
            r.fulfill(json={})
        else:
            r.fulfill(json={**state, **settings, **quick_state})

    page.route("**/*", route)
    page.goto("http://robot.test/")
    page.wait_for_selector("#app")
    box = page.locator("#map").bounding_box()
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    return page, commands, x, y


def send(page, button):
    with page.expect_response(lambda r: r.request.method == "POST"):
        page.click(button)


def test_drag_to_aim(browser):
    page, commands, x, y = robot_page(browser)
    assert page.locator('input[type="range"]:visible').count() == 0
    mouse = page.mouse
    mouse.move(x, y)
    mouse.down()
    mouse.move(x + 60, y - 80, steps=6)
    page.wait_for_timeout(420)  # a fresh map state must not reset the preview
    assert page.is_disabled("#go") and page.is_hidden("#go")
    page.wait_for_function("routeTarget?.route?.length === 3")
    assert not commands
    mouse.up()
    assert not commands
    send(page, "#go")
    assert commands[-1]["op"] == "go"
    assert commands[-1]["p"] == pytest.approx([0, 0], abs=0.01)
    assert commands[-1]["yaw"] == pytest.approx(math.atan2(80, 60), abs=0.01)
    page.click("#places button")
    mouse.move(x, y)
    mouse.down()
    mouse.move(x - 60, y)
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    mouse.up()
    page.click("#initial")
    assert page.is_hidden("#go") and page.is_visible("#poseHelp")
    send(page, "#initial")
    assert commands[-1] == {"op": "initial", "p": [1, 2], "yaw": 0.73}
    page.click("#panMap")
    mouse.move(x, y)
    mouse.down()
    mouse.move(x + 30, y + 30)
    mouse.up()
    page.click("#panMap")
    mouse.click(x + 30, y + 30)
    send(page, "#go")
    assert commands[-1]["p"] == pytest.approx([0, 0], abs=0.01)
    assert commands[-1]["yaw"] == 0
    page.close()


def test_touch_and_edit(browser):
    page, commands, x, y = robot_page(browser, True)
    session = page.context.new_cdp_session(page)

    def touch(kind, *points):
        session.send(
            "Input.dispatchTouchEvent",
            {"type": kind, "touchPoints": [{"x": u, "y": v} for u, v in points]},
        )

    touch("touchStart", (x, y))
    touch("touchMove", (x, y + 65))
    touch("touchEnd")
    assert not commands
    send(page, "#go")
    assert commands[-1]["p"] == pytest.approx([0, 0], abs=0.02)
    assert commands[-1]["yaw"] == pytest.approx(-math.pi / 2, abs=0.01)
    page.click('[data-tab="edit"]')
    page.select_option("#kind", "home")
    page.fill("#name", "Док")
    page.evaluate("window.scrollTo(0,0)")
    touch("touchStart", (x, y))
    touch("touchMove", (x, y - 60))
    touch("touchEnd")
    send(page, "#add")
    dock = commands[-1]["items"][-1]
    assert dock["kind"] == "home"
    assert dock["yaw"] == pytest.approx(math.pi / 2, abs=0.01)
    assert dock["points"][0] == pytest.approx([0, 0], abs=0.02)
    page.close()


def test_wall_and_zoom(browser):
    page, commands, x, y = robot_page(browser)
    page.click("#plus")
    page.click('[data-tab="edit"]')
    page.select_option("#kind", "wall")
    page.fill("#name", "Стена")
    mouse = page.mouse
    mouse.click(x - 50, y)
    mouse.click(x + 50, y)
    mouse.move(x - 50, y)
    mouse.down()
    mouse.move(x - 50, y - 40)
    mouse.up()
    send(page, "#add")
    wall = commands[-1]["items"][-1]
    assert wall["kind"] == "wall"
    start, end = wall["points"]
    assert start[0] < 0 < end[0]
    assert start[1] > 0 and end[1] == pytest.approx(0, abs=0.01)
    page.close()


@pytest.mark.parametrize("mobile", [False, True])
def test_delete_only_from_map(browser, mobile):
    page, commands, x, y = robot_page(browser, mobile)
    remove = page.get_by_role("button", name="Удалить «ковёр»")
    assert remove.count() == 0
    page.click('[data-tab="edit"]')
    assert page.locator("#objects button").all_text_contents() == [
        "Изменить",
        "Изменить",
    ]
    box = remove.bounding_box()
    assert box["x"] + 20 > x and box["y"] + 20 < y
    page.click("#plus")
    zoomed = remove.bounding_box()
    assert zoomed["x"] > box["x"] and zoomed["y"] < box["y"]
    page.click("#panMap")
    assert not remove.is_visible()
    page.click("#panMap")
    page.select_option("#kind", "zone")
    page.fill("#name", "Черновик")
    page.mouse.click(x - 50, y + 50)
    assert "Точек · 1" in page.inner_text("#help")
    press = remove.tap if mobile else remove.click
    questions = []

    def cancel(dialog):
        questions.append(dialog.message)
        dialog.dismiss()

    page.once("dialog", cancel)
    press()
    assert questions == ["Удалить «ковёр»?"]
    assert not commands and remove.is_visible()
    assert "Точек · 1" in page.inner_text("#help")
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_response(lambda r: r.request.method == "POST"):
        press()
    assert len(commands) == 1 and commands[0]["op"] == "edit"
    assert [item["name"] for item in commands[0]["items"]] == ["Кухня"]
    remove.wait_for(state="hidden")
    assert page.input_value("#name") == "Черновик"
    assert "Точек · 1" in page.inner_text("#help")
    page.close()


@pytest.mark.parametrize("mobile", [False, True])
def test_move_area_preserves_shape(browser, mobile):
    page, commands, _, _ = robot_page(browser, mobile)
    page.click('[data-tab="edit"]')
    page.locator("#objects button").last.click()
    page.click("#plus")
    box = page.locator("#map").bounding_box()
    k = 1.3 * min(box["width"] - 32, box["height"] - 40) / 5
    x = round(box["x"] + box["width"] / 2 - 0.4 * k)
    y = round(box["y"] + box["height"] / 2 + 0.25 * k)
    remove = page.get_by_role("button", name="Удалить «ковёр»")
    before = remove.bounding_box()
    if mobile:
        session = page.context.new_cdp_session(page)

        def touch(kind, *points):
            session.send(
                "Input.dispatchTouchEvent",
                {"type": kind, "touchPoints": [{"x": u, "y": v} for u, v in points]},
            )

        touch("touchStart", (x, y))
        touch("touchMove", (x + 30, y + 10))
        touch("touchCancel")
        assert remove.bounding_box() == before
        touch("touchStart", (x, y))
        touch("touchMove", (x + 46, y - 32))
    else:
        page.mouse.move(x, y)
        assert (
            page.locator("#map").evaluate("el => getComputedStyle(el).cursor") == "grab"
        )
        page.mouse.click(x, y)
        page.mouse.down()
        page.mouse.move(x + 46, y - 32, steps=10)
    page.wait_for_timeout(450)
    moved = remove.bounding_box()
    assert moved["x"] - before["x"] == pytest.approx(46, abs=1)
    assert moved["y"] - before["y"] == pytest.approx(-32, abs=1)
    if mobile:
        touch("touchEnd")
    else:
        page.mouse.up()
    assert not commands
    assert "Точек · 4" in page.inner_text("#help")
    send(page, "#add")
    item = commands[-1]["items"][-1]
    assert item["name"] == "ковёр" and item["kind"] == "zone"
    assert len(item["points"]) == 4
    for (a, b), out in zip(
        [(-1, -1), (0.2, -1), (0.2, 0.5), (-1, 0.5)], item["points"]
    ):
        assert out == pytest.approx([a + 46 / k, b + 32 / k], abs=0.001)
    page.close()


def test_new_object_types(browser):
    page, commands, *_ = robot_page(browser)
    page.click('[data-tab="edit"]')
    assert page.locator("#kind option").all_text_contents() == [
        "Место",
        "Комната",
        "Виртуальная стена",
        "Запретная зона",
        "Подход к доку",
    ]
    assert not commands
    page.close()


@pytest.mark.parametrize("mobile", [False, True])
def test_zoom_keeps_point_under_cursor_after_pan(browser, mobile):
    page, commands, x, y = robot_page(browser, mobile)
    mouse = page.mouse
    mouse.move(x, y)
    mouse.down(button="middle")
    mouse.move(x + 43, y - 28, steps=4)
    mouse.up(button="middle")
    anchor = {"clientX": round(x * 0.42), "clientY": round(y * 1.37)}

    def read_point():
        return page.evaluate("e => mapPoint(e)", anchor)

    before = read_point()
    mouse.move(anchor["clientX"], anchor["clientY"])
    mouse.wheel(0, -100)
    page.wait_for_function("scale > 1")
    assert read_point() == pytest.approx(before)
    mouse.wheel(0, 100)
    page.wait_for_function("Math.abs(scale - 1) < 1e-8")
    assert read_point() == pytest.approx(before)
    for delta, limit in [(-8, 10), (8, 0.6)]:
        page.evaluate(
            """({anchor,delta}) => {
          const el=document.getElementById('map');
          for (let i=0;i<42;i++) {
            const event = new WheelEvent('wheel', {...anchor,deltaY:delta,ctrlKey:true,bubbles:true,cancelable:true});
            if(el.dispatchEvent(event)) throw Error('page zoom was not prevented');
          }
        }""",
            {"anchor": anchor, "delta": delta},
        )
        assert page.evaluate("scale") == limit
        assert read_point() == pytest.approx(before)
    page.evaluate(
        """anchor => {
      for (const [type,value] of [['gesturestart',1],['gesturechange',1.25],['gesturechange',1.5]]) {
        const event=new MouseEvent(type,{...anchor,bubbles:true,cancelable:true});
        Object.defineProperty(event,'scale',{value});
        document.getElementById("map").dispatchEvent(event);
      }
    }""",
        anchor,
    )
    assert page.evaluate("scale") == pytest.approx(0.9)
    assert read_point() == pytest.approx(before)
    page.click("#fit")
    assert page.evaluate("[scale,dx,dy]") == [1, 0, 0]
    assert not commands
    page.close()


def test_remote_controls(browser):
    page, commands, *_ = robot_page(browser)
    page.evaluate("""() => {
        window.WebSocket = class {
            readyState = 1;
            send(data) { window.released = JSON.parse(data).held === false; }
            close() {}
        };
    }""")
    page.click('[data-tab="control"]')
    assert page.is_hidden("#light")
    assert page.locator(".arrow-keys kbd").count() == 4
    page.keyboard.down("ArrowLeft")
    assert page.is_visible("#ArrowLeft.held")
    page.keyboard.up("ArrowLeft")
    assert page.evaluate("window.released")
    assert not page.locator("kbd.held").count()
    for width in (1200, 393, 320):
        page.set_viewport_size({"width": width, "height": 840})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        pad = page.locator("#pad").bounding_box()
        lamp = page.locator("#lamp").bounding_box()
        assert lamp["x"] >= pad["x"] + pad["width"]
    send(page, "#lamp")
    page.wait_for_selector('#lamp[aria-pressed="true"]')
    send(page, "#lamp")
    page.wait_for_selector('#lamp[aria-pressed="false"]')
    assert commands == [{"op": "lamp", "on": True}, {"op": "lamp", "on": False}]
    page.get_by_role("button", name="Настройки").click()
    assert page.is_visible("#sounds") and page.is_visible("#systemStats")
    assert page.is_visible("#light")
    assert not page.locator("#metrics, #events").count()
    for title in ("Диагностика", "События"):
        assert not page.get_by_text(title, exact=True).count()
    assert page.is_hidden("#lamp")
    page.close()


def test_settings_switches_sync_between_computer_and_phone(browser):
    settings = {"sounds": True, "light": {"auto": False}, "auto_shutdown": True}
    desktop, desktop_commands, *_ = robot_page(browser, settings=settings)
    phone, phone_commands, *_ = robot_page(browser, mobile=True, settings=settings)
    phone.set_viewport_size({"width": 320, "height": 720})
    switches = (
        ("sounds", "Звуки событий", "true"),
        ("light", "Автосвет", "false"),
        ("autoShutdown", "Выключать Jetson при заряде 5% и ниже", "true"),
    )
    for page in (desktop, phone):
        page.get_by_role("button", name="Настройки").click()
        for key, label, initial in switches:
            control = page.get_by_role("switch", name=label)
            pw.expect(control).to_have_id(key)
            pw.expect(control).to_have_attribute("aria-checked", initial)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    # At phone width the long label should wrap inside its row, leaving
    # the right-hand edge clear for the switch.
    assert phone.locator("#autoShutdown").evaluate("""el => {
        const range = document.createRange();
        const text = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        const lines = [];
        while (text.nextNode()) {
            if (!text.currentNode.textContent.trim()) continue;
            range.selectNodeContents(text.currentNode);
            lines.push(...range.getClientRects());
        }
        const box = el.getBoundingClientRect();
        return el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight
            && lines.length > 1 && lines[0].top < lines.at(-1).top
            && lines.every(r => r.right <= box.right - 28);
    }""")
    send(desktop, "#sounds")
    pw.expect(phone.locator("#sounds")).to_have_attribute("aria-checked", "false")
    phone.tap("#light")
    pw.expect(desktop.locator("#light")).to_have_attribute("aria-checked", "true")
    box = phone.locator("#autoShutdown").bounding_box()
    phone.tap("#autoShutdown", position={"x": box["width"] - 30, "y": box["height"] / 2})
    pw.expect(desktop.locator("#autoShutdown")).to_have_attribute("aria-checked", "false")
    desktop.reload()
    desktop.get_by_role("button", name="Настройки").click()
    pw.expect(desktop.locator("#autoShutdown")).to_have_attribute("aria-checked", "false")
    send(desktop, "#autoShutdown")
    pw.expect(phone.locator("#autoShutdown")).to_have_attribute("aria-checked", "true")
    assert desktop_commands == [
        {"op": "sounds", "on": False},
        {"op": "auto_shutdown", "on": True},
    ]
    assert phone_commands == [
        {"op": "light", "auto": True},
        {"op": "auto_shutdown", "on": False},
    ]
    desktop.close()
    phone.close()


def test_shutdown_countdown_cancel_once_across_devices(browser):
    settings = {"sounds": True, "light": {"auto": False}, "auto_shutdown": True}
    desktop, desktop_commands, *_ = robot_page(browser, settings=settings)
    phone, phone_commands, *_ = robot_page(browser, mobile=True, settings=settings)
    pages = (desktop, phone)
    for page in pages:
        pw.expect(page.locator("#shutdownDialog")).to_be_hidden()
        pw.expect(page.locator("#shutdownPending")).to_be_hidden()
    settings.update(shutdown_in=17, shutdown_id="first-alert")
    for page in pages:
        dialog = page.locator("dialog#shutdownDialog:modal")
        pw.expect(dialog).to_be_visible()
        warning = dialog.locator("#shutdownWarning")
        pw.expect(warning).to_have_attribute("role", "status")
        pw.expect(warning).to_contain_text("17")
        pw.expect(dialog.locator("#cancelShutdown")).to_have_text("Отменить в этот раз")
        pw.expect(dialog.locator("#hideShutdown")).to_have_text("Свернуть")

    desktop.click("#hideShutdown")
    desktop.click('[data-tab="log"]')
    settings["shutdown_in"] = 11
    pw.expect(desktop.locator("#shutdownPending")).to_contain_text("11")
    pw.expect(desktop.locator("#shutdownDialog")).to_be_hidden()
    pw.expect(phone.locator("#shutdownWarning")).to_contain_text("11")
    desktop.click("#shutdownPending")
    pw.expect(desktop.locator("#shutdownDialog:modal")).to_be_visible()
    desktop.click("#hideShutdown")
    assert not desktop_commands and not phone_commands
    phone.tap("#cancelShutdown")
    for page in pages:
        pw.expect(page.locator("#shutdownDialog")).to_be_hidden()
        pw.expect(page.locator("#shutdownPending")).to_be_hidden()
        pw.expect(page.locator("#autoShutdown")).to_have_attribute("aria-checked", "true")
    assert phone_commands == [{"op": "cancel_shutdown", "id": "first-alert"}]
    assert not desktop_commands and settings["auto_shutdown"] is True

    # A previous dismissal or cancellation must not silence the next alert.
    settings.update(shutdown_in=25, shutdown_id="second-alert")
    for page in pages:
        pw.expect(page.locator("#shutdownDialog:modal")).to_be_visible()
        pw.expect(page.locator("#shutdownWarning")).to_contain_text("25")
    desktop.click("#hideShutdown")
    send(desktop, "#autoShutdown")
    # Disabling the feature cancels even if a stale timer is still reported.
    for page in pages:
        pw.expect(page.locator("#shutdownDialog")).to_be_hidden()
        pw.expect(page.locator("#shutdownPending")).to_be_hidden()
        page.close()
    assert desktop_commands == [{"op": "auto_shutdown", "on": False}]


def test_settings_failed_write_and_disconnect(browser):
    page, commands, *_ = robot_page(browser)
    page.get_by_role("button", name="Настройки").click()

    def fail_write(route):
        if route.request.method == "POST":
            route.fulfill(status=503, json={"detail": "Ошибка записи"})
        else:
            route.fallback()

    page.route("**/api/home", fail_write)
    send(page, "#autoShutdown")
    pw.expect(page.locator("#notice")).to_be_visible()
    pw.expect(page.locator("#autoShutdown")).to_have_attribute("aria-checked", "true")
    pw.expect(page.locator("#autoShutdown")).to_be_enabled()
    page.route("**/api/home", lambda r: r.abort())
    page.get_by_text("Нет связи", exact=True).wait_for()
    for key in ("sounds", "light", "autoShutdown"):
        pw.expect(page.locator("#" + key)).to_be_disabled()
    assert not commands
    page.close()


def test_quick_actions_assign_persist_edit_and_disconnect(browser):
    page, commands, *_ = robot_page(browser)
    slots = page.locator("#quickActions .quick-slot")
    assert slots.count() == 8
    assert all(text.strip() == "+" for text in slots.all_text_contents())
    slot = slots.first
    slot.click()
    menu = page.locator("#quickMenu")
    with page.expect_response(QUICK_URL):
        menu.locator('[data-action="lamp"]').click()
    pw.expect(menu).to_be_hidden()
    assert not commands
    page.reload()
    page.wait_for_selector("#app")
    pw.expect(slot).to_have_attribute("aria-pressed", "false")
    assert not commands
    with page.expect_response(lambda r: r.request.method == "POST"):
        slot.click()
    pw.expect(slot).to_have_attribute("aria-pressed", "true")
    assert page.get_attribute("#lamp", "aria-pressed") == "true"
    assert commands == [{"op": "lamp", "on": True}]
    slot.click(button="right")
    menu.locator('[data-action="find"]').click()
    pw.expect(slot).to_have_attribute("data-action", "find")
    assert len(commands) == 1
    with page.expect_response(lambda r: r.request.method == "POST"):
        slot.click()
    assert commands == [{"op": "lamp", "on": True}, {"op": "find"}]
    slot.click(button="right")
    menu.locator('[data-action="clear"]').click()
    pw.expect(slot).to_have_text("+")
    slots.last.click()
    with page.expect_response(QUICK_URL):
        menu.locator('[data-action="lamp"]').click()
    page.reload()
    page.wait_for_selector("#app")
    assert slot.inner_text().strip() == "+"
    pw.expect(slots.last).to_have_attribute("aria-pressed", "true")
    page.route("**/api/home", lambda r: r.abort())
    page.get_by_text("Нет связи", exact=True).wait_for()
    pw.expect(slots.last).to_be_disabled()
    assert len(commands) == 2
    page.close()


def test_quick_stop_available_during_assignment_save(browser):
    page, commands, *_ = robot_page(browser)
    slots = page.locator("#quickActions .quick-slot")
    slots.last.click()
    page.click('#quickMenu button[data-action="stop"]')
    pw.expect(slots.last).to_have_attribute("aria-label", "Кнопка 8 · Стоп")
    assert not commands
    pending = []
    page.route(QUICK_URL, pending.append)
    slots.first.click()
    with page.expect_request(QUICK_URL):
        page.click('#quickMenu [data-action="find"]')
    pw.expect(slots.first).to_be_disabled()
    pw.expect(slots.last).to_be_enabled()
    with page.expect_response(lambda r: r.request.method == "POST"):
        slots.last.click()
    assert commands == [{"op": "stop"}]
    pending[0].fulfill(json={"quick_actions": ["find"] + [None] * 6 + ["stop"]})
    pw.expect(slots.first).to_be_enabled()
    page.close()


@pytest.mark.parametrize("action", ["reboot", "shutdown"])
def test_quick_power_actions_require_confirmation(browser, action):
    page, commands, *_ = robot_page(browser)
    power = []

    def record_power(route):
        power.append((route.request.method, route.request.url))
        route.fulfill(json={"ok": True})

    page.route("**/api/reboot", record_power)
    page.route("**/api/shutdown", record_power)
    slot = page.locator("#quickActions .quick-slot").nth(1)
    slot.click()
    page.click(f'#quickMenu button[data-action="{action}"]')
    pw.expect(slot).to_have_attribute("data-action", action)
    assert not commands and not power
    dialogs = []

    def cancel(dialog):
        dialogs.append(dialog.message)
        dialog.dismiss()

    page.once("dialog", cancel)
    slot.click()
    assert len(dialogs) == 1 and not power
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_response(f"http://robot.test/api/{action}"):
        slot.click()
    assert power == [("POST", f"http://robot.test/api/{action}")]
    assert not commands
    page.close()


def test_quick_actions_header_layout(browser):
    shared = {"quick_actions": [None] * 7 + ["stop"]}
    settings = {
        "light": {"auto": False},
        "voltage": 16.8,
        "odom_age": 0.01,
        "battery_percent": 100,
        "charging_likely": True,
    }
    page, commands, *_ = robot_page(browser, quick_state=shared, settings=settings)
    for width in (320, 393, 536, 768, 901, 1200):
        page.set_viewport_size({"width": width, "height": 568})
        assert page.evaluate("""() => {
            const rect = el => el.getBoundingClientRect();
            const buttons = Array.from(document.querySelectorAll(".quick-slot"), rect);
            const edit = rect($("quickEdit"));
            const power = rect(document.querySelector("header .mono"));
            return buttons.length === 8 &&
                new Set(buttons.map(b => b.x)).size === (innerWidth <= 393 ? 4 : 8) &&
                buttons.every(b => b.width === 44 && b.height === 44 && b.right <= edit.x) &&
                edit.right <= innerWidth && power.right <= innerWidth &&
                (edit.right <= power.x || power.bottom <= edit.top);
        }"""), width
    assert not commands
    page.close()


def test_quick_actions_mobile_long_press(browser):
    page, commands, *_ = robot_page(browser, mobile=True)
    page.set_viewport_size({"width": 320, "height": 720})
    slots = page.locator("#quickActions .quick-slot")
    menu = page.locator("#quickMenu")
    for slot in (slots.first, slots.last):
        slot.tap()
        menu.wait_for()
        assert menu.evaluate("""el => {
            const r = el.getBoundingClientRect();
            return r.x >= 0 && r.right <= innerWidth && r.bottom <= innerHeight;
        }""")
        page.keyboard.press("Escape")
        pw.expect(menu).to_be_hidden()
    slots.last.tap()
    menu.locator('[data-action="find"]').tap()
    pw.expect(slots.last).to_have_attribute("data-action", "find")
    assert not commands
    point = slots.last.evaluate("""el => {
        const r = el.getBoundingClientRect();
        return {x:r.x+r.width/2, y:r.y+r.height/2};
    }""")
    session = page.context.new_cdp_session(page)
    session.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [point]})
    menu.wait_for()
    session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    menu.locator('[data-action="clear"]').tap()
    pw.expect(slots.last).to_have_text("+")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not commands
    page.close()


def test_quick_editor_arrows_do_not_drive(browser):
    page, commands, *_ = robot_page(browser)
    page.evaluate("""() => {
        window.driveConnections = 0;
        window.WebSocket = class {
            constructor() { window.driveConnections++; }
            close() {}
        };
    }""")
    page.click('[data-tab="control"]')
    slot = page.locator("#quickActions .quick-slot").first
    slot.click()
    page.click('#quickMenu [data-action="lamp"]')
    pw.expect(slot).to_have_attribute("data-action", "lamp")
    page.click("#quickEdit")
    page.keyboard.press("ArrowRight")
    slot.click()
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    pw.expect(slot).to_have_attribute("data-action", "find")
    page.click("#quickEdit")
    slot.click()
    page.click('#quickMenu [data-action="clear"]')
    pw.expect(slot).to_have_text("+")
    pw.expect(page.locator("#quickEdit")).to_be_hidden()
    assert not commands and not page.evaluate("window.driveConnections")
    page.keyboard.press("ArrowLeft")
    assert page.evaluate("window.driveConnections") == 1
    page.close()


def test_quick_actions_sync_across_computer_and_phone(browser):
    shared = {"quick_actions": None}
    computer, desktop_commands, *_ = robot_page(browser, quick_state=shared)
    phone, mobile_commands, *_ = robot_page(browser, mobile=True, quick_state=shared)
    assert computer.context != phone.context
    desktop_slots = computer.locator("#quickActions .quick-slot")
    mobile_slots = phone.locator("#quickActions .quick-slot")
    assert shared["quick_actions"] is None

    desktop_slots.first.click()
    computer.click('#quickMenu [data-action="lamp"]')
    pw.expect(mobile_slots.first).to_have_attribute("data-action", "lamp")
    mobile_slots.last.tap()
    # A press begun on "+" must not run a newly assigned action on release.
    desktop_slots.last.hover()
    computer.mouse.down()
    phone.tap('#quickMenu [data-action="find"]')
    pw.expect(desktop_slots.last).to_have_attribute("data-action", "find")
    computer.mouse.up()
    pw.expect(desktop_slots.first).to_have_attribute("data-action", "lamp")
    desktop_slots.last.click(button="right")
    computer.click('#quickMenu [data-action="clear"]')
    pw.expect(mobile_slots.last).to_have_text("+")
    assert shared["quick_actions"] == ["lamp"] + [None] * 7
    assert not desktop_commands and not mobile_commands
    computer.close()
    phone.close()


def test_quick_actions_import_legacy_buttons_once(browser):
    shared = {"quick_actions": None}
    page, commands, *_ = robot_page(browser, quick_state=shared)
    page.evaluate("""localStorage.setItem("tb.quickActions",
        JSON.stringify(["find", "explore", null, "lamp"]))""")
    with page.expect_response(QUICK_URL) as imported:
        page.reload()
    expected = ["find", None, None, "lamp"] + [None] * 4
    assert imported.value.request.post_data_json == {"initial": expected}
    assert shared["quick_actions"] == expected
    slots = page.locator("#quickActions .quick-slot")
    pw.expect(slots.nth(3)).to_have_attribute("data-action", "lamp")
    pw.expect(slots.last).to_have_text("+")
    page.wait_for_function('localStorage.getItem("tb.quickActions") === null')

    # A browser that still has an old layout must respect even an explicit clear.
    for existing in (["reboot", None, None, None], [None] * 4):
        shared["quick_actions"] = existing
        page.evaluate("""localStorage.setItem("tb.quickActions",
            JSON.stringify(["lamp", null, null, null]))""")
        page.reload()
        page.wait_for_selector("#app")
        pw.expect(slots.first).to_have_attribute("data-action", existing[0] or "")
        page.wait_for_function('localStorage.getItem("tb.quickActions") === null')
        assert shared["quick_actions"] == existing
    assert not commands
    page.close()


def test_quick_actions_failed_save_keeps_existing_assignment(browser):
    shared = {"quick_actions": ["lamp", None, None, None]}
    page, commands, *_ = robot_page(browser, quick_state=shared)
    page.route(
        QUICK_URL, lambda r: r.fulfill(status=503, json={"detail": "Ошибка записи"})
    )
    slot = page.locator("#quickActions .quick-slot").first
    slot.click(button="right")
    with page.expect_response(QUICK_URL):
        page.click('#quickMenu [data-action="find"]')
    pw.expect(page.locator("#notice")).to_be_visible()
    pw.expect(slot).to_have_attribute("data-action", "lamp")
    pw.expect(slot).to_be_enabled()
    assert not commands
    page.close()


def test_quick_actions_reject_unlisted_stored_commands(browser):
    shared = {"quick_actions": None}
    page, commands, *_ = robot_page(browser, quick_state=shared)
    page.evaluate("""localStorage.setItem("tb.quickActions",
        JSON.stringify(["explore", "constructor", "__proto__", null]))""")
    page.reload()
    page.wait_for_selector("#app")
    slots = page.locator("#quickActions .quick-slot")
    assert slots.count() == 8
    assert all(text.strip() == "+" for text in slots.all_text_contents())
    slots.first.click()
    page.wait_for_selector("#quickMenu")
    assert shared["quick_actions"] is None
    assert not commands
    page.close()


def test_relocalization_status(browser):
    page, commands, *_ = robot_page(browser)
    status = page.evaluate("""() => {
        Object.assign(state, {mapping:false, saved:true, locating:true, pose:null, fault:"Ищу положение на карте"});
        render();
        const searching = [$("mapTitle").textContent, $("go").disabled, $("initial").hidden];
        Object.assign(state, {locating:false, pose:[1, 0, 0.1], fault:null});
        render();
        return [...searching, $("mapTitle").textContent];
    }""")
    assert status == ["Ищу положение", True, False, "Карта квартиры"]
    assert not commands
    page.close()


def test_header_charging_indicator(browser):
    page, commands, *_ = robot_page(browser, mobile=True)
    page.set_viewport_size({"width": 320, "height": 800})
    assert page.is_hidden("#charging")
    snapshot = page.evaluate("""() => {
        function read(charging_likely, odom_age) {
            Object.assign(state, {voltage:16.72, battery_percent:98, charging_likely, odom_age});
            render();
            return [$("power").textContent, $("charging").offsetWidth > 0,
                    document.querySelector("header").scrollWidth <= innerWidth];
        }
        return [read(true,0.1),read(false,0.1),read(true,0.6),read(true,0.1)];
    }""")
    assert snapshot == [
        ["98%", True, True],
        ["98%", False, True],
        ["—", False, True],
        ["98%", True, True],
    ]
    page.route("**/api/home", lambda r: r.abort())
    page.get_by_text("Нет связи", exact=True).wait_for()
    assert page.is_hidden("#charging")
    assert not commands
    page.close()


@pytest.mark.parametrize("mobile", [True, False])
def test_go_tracks_destination(browser, mobile):
    page, commands, x, y = robot_page(browser, mobile)
    assert page.get_by_role("button", name="Карта", exact=True).is_visible()
    assert not page.locator("#ride #go, #destination").count()
    page.mouse.click(x, y)
    page.wait_for_selector("#go:enabled")
    go = page.locator("#go").bounding_box()
    assert go["y"] + go["height"] < y and go["x"] < x < go["x"] + go["width"]
    page.mouse.click(x, page.locator("#map").bounding_box()["y"] + 35)
    page.wait_for_selector("#go:enabled")
    assert (
        page.locator("#go").bounding_box()["y"]
        > page.locator("#map").bounding_box()["y"] + 35
    )
    page.click('[data-tab="edit"]')
    assert page.is_hidden("#go")
    page.click('[data-tab="ride"]')
    page.route(
        "**/api/preview?*",
        lambda r: r.fulfill(status=409, json={"detail": "Нет маршрута"}),
    )
    page.mouse.click(x, y)
    page.wait_for_function(
        "document.getElementById('feedback').textContent==='Нет маршрута'"
    )
    assert page.is_disabled("#go") and not commands
    page.close()


def test_reset_available_after_carry(browser):
    page, commands, *_ = robot_page(browser)
    page.route(
        "**/api/home",
        lambda r: (
            r.fallback()
            if r.request.method == "POST"
            else r.fulfill(
                json={
                    "mapping": True,
                    "map_session": "test",
                    "map": None,
                    "pose": None,
                    "items": [],
                    "scan_mismatch": True,
                    "fault": "Перенос",
                    "mode": "idle",
                    "speed": [0, 0],
                    "cmd": [0, 0],
                    "light": {},
                    "events": [],
                }
            )
        ),
    )
    page.wait_for_function("state.map_session==='test'")
    assert page.is_disabled("#explore") and page.is_enabled("#resetMap")
    page.once("dialog", lambda d: d.dismiss())
    page.click("#resetMap")
    assert not commands
    page.once("dialog", lambda d: d.accept())
    send(page, "#resetMap")
    assert commands == [{"op": "reset", "session": "test", "confirm": True}]
    page.close()


def test_remote_speed_steps(browser):
    page, commands, *_ = robot_page(browser)
    page.evaluate("""() => {
        window.WebSocket = class {
            readyState = 1;
            send(data) { window.released = !JSON.parse(data).held; }
            close() {}
        };
    }""")
    page.click('[data-tab="control"]')
    for key, maximum in (
        ("ArrowUp", [0.5, 0]),
        ("ArrowDown", [-0.5, 0]),
        ("ArrowLeft", [0, 1.6]),
        ("ArrowRight", [0, -1.6]),
    ):
        for step in (0.25, 0.5, 0.75, 1, 1):
            page.keyboard.down(key)
            page.keyboard.down(key)
            assert page.evaluate("velocity") == pytest.approx(
                [v * step for v in maximum]
            )
            assert page.locator("#knob").inner_text() == f"{step:.0%}"
            assert page.evaluate(
                "Math.hypot(new DOMMatrix(knob.style.transform).e,new DOMMatrix(knob.style.transform).f)/stickRadius()"
            ) == pytest.approx(step)
            page.keyboard.up(key)
            assert page.evaluate(
                "window.released && velocity.every(x=>x===0) && !knob.style.transform"
            )
    page.wait_for_timeout(650)
    page.keyboard.down("ArrowRight")
    assert page.evaluate("velocity") == [0, -0.4]
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert page.evaluate("velocity") == [0, 0]
    page.keyboard.up("ArrowRight")
    page.keyboard.down("ArrowRight")
    assert page.evaluate("velocity") == [0, -0.4]
    page.keyboard.up("ArrowRight")
    assert not commands
    page.close()


def test_touch_stick_speed(browser):
    page, commands, *_ = robot_page(browser, mobile=True)
    page.evaluate("""() => {
        window.WebSocket = class {
            readyState = 1;
            send(data) { window.released = !JSON.parse(data).held; }
            close() {}
        };
    }""")
    page.click('[data-tab="control"]')
    page.locator("#pad").scroll_into_view_if_needed()
    box = page.locator("#pad").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    radius = box["width"] / 2
    cdp = page.context.new_cdp_session(page)

    def touch(kind, dx=0, dy=0):
        cdp.send(
            "Input.dispatchTouchEvent",
            {
                "type": kind,
                "touchPoints": []
                if kind == "touchEnd"
                else [{"x": x + dx, "y": y + dy}],
            },
        )

    touch("touchStart")
    assert page.evaluate("velocity") == [0, 0]
    touch("touchMove", 0, -box["height"] / 2)
    page.wait_for_function("velocity[0] > 0.499")
    touch("touchMove", 0, -(radius + 6) / 2)
    page.wait_for_function("Math.abs(velocity[0]-0.25) < 0.005")
    touch("touchMove", radius, radius)
    page.wait_for_function("velocity[0]<0 && velocity[1]<0")
    assert page.evaluate(
        "Math.hypot(velocity[0]/0.5,velocity[1]/1.6)"
    ) == pytest.approx(1)
    touch("touchEnd")
    page.wait_for_function("window.released && velocity.every(x=>x===0)")
    assert not commands
    page.close()


def test_map_library_mobile(browser):
    import re

    page, commands, *_ = robot_page(browser, mobile=True)
    data = {
        "mode": "idle",
        "mapping": True,
        "map_session": "one",
        "scan": [],
        "plan": [],
        "speed": [0, 0],
        "cmd": [0, 0],
        "light": {},
        "events": [],
        "pose": [0, 0, 0],
        "items": [],
        "map": {"w": 100, "h": 100, "r": 0.05, "origin": [-2.5, -2.5], "revision": ""},
    }
    page.route(
        "**/api/home",
        lambda r: r.fulfill(json=data) if r.request.method == "GET" else r.fallback(),
    )
    page.route(
        "**/api/maps",
        lambda r: r.fulfill(
            json={
                "current": None,
                "maps": [{"id": "floor-123", "name": "Дом", "created": 1797696010}],
            }
        ),
    )
    page.wait_for_function("state?.map_session==='one'")
    page.click("#save")
    assert re.fullmatch(
        r"Карта \d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}", page.input_value("#mapName")
    )
    page.click("#cancelMap")
    assert not commands
    page.click("#save")
    page.fill("#mapName", "Моя квартира")
    send(page, "#submitMap")
    assert commands == [{"op": "save", "session": "one", "name": "Моя квартира"}]
    page.click("#mapsToggle")
    page.wait_for_selector(".mapCard")
    assert (
        page.get_attribute(".mapCard img", "src") == "/api/maps/floor-123/preview.png"
    )
    page.set_viewport_size({"width": 320, "height": 840})
    assert page.evaluate(
        "document.documentElement.scrollWidth <= innerWidth && $('libraryList').scrollWidth <= $('libraryList').clientWidth"
    )
    page.click(".rename")
    assert page.input_value("#mapName") == "Дом"
    page.fill("#mapName", "Первый этаж")
    send(page, "#submitMap")
    assert commands[-1] == {
        "op": "rename_map",
        "id": "floor-123",
        "name": "Первый этаж",
    }
    page.once("dialog", lambda d: d.dismiss())
    page.click(".loadMap")
    assert len(commands) == 2
    page.once("dialog", lambda d: d.accept())
    send(page, ".loadMap")
    assert commands[-1] == {
        "op": "load",
        "session": "one",
        "confirm": True,
        "id": "floor-123",
    }
    page.close()


def test_legend_stays_with_map_and_recovery_status(browser):
    page, commands, *_ = robot_page(browser)
    page.click('[data-tab="control"]')
    page.evaluate("""() => { $("cam").style.height="620px"; }""")
    for width in [1200, 393, 320]:
        page.set_viewport_size({"width": width, "height": 760})
        scene = page.locator("#scene").bounding_box()
        labels = page.locator("#foot .mapKey").bounding_box()
        assert 0 < labels["y"] - scene["y"] - scene["height"] < 20
        assert abs(scene["x"] - labels["x"]) <= 4
        assert labels["x"] + labels["width"] <= scene["x"] + scene["width"]
    assert page.evaluate("""() => {
        Object.assign(state,{mode:"recover",avoid:[[0.31,0]]});render();
        const text=$("mode").textContent;
        openTab("edit");state.mode="detour";render();
        return [text,$("mode").textContent,$("avoidKey").hidden];
    }""") == ["Выход из застревания", "Поиск объезда", False]
    assert page.evaluate("""() => {
        state.avoid = [];
        state.contacts = [];
        render();
        const empty = map.toDataURL();
        if (!$("avoidKey").hidden) return false;
        state.contacts = [[[1.07, .85], [1.27, .85], [1.27, 1.15], [1.07, 1.15]]];
        render();
        return !$("avoidKey").hidden && empty !== map.toDataURL();
    }""")
    assert not commands
    page.close()


def test_stick_turn_stays_pure_with_jitter(browser):
    page, commands, *_ = robot_page(browser)
    page.evaluate(
        """() => {window.WebSocket=class {readyState=1;send(data){window.last=JSON.parse(data)}close(){}}}"""
    )
    page.click('[data-tab="control"]')
    box = page.locator("#pad").bounding_box()
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    for sign, key in [(-1, "ArrowLeft"), (1, "ArrowRight")]:
        page.mouse.move(x, y)
        page.mouse.down()
        for drift in [0, -4, 12, 3, 7, -1]:
            page.mouse.move(x + sign * 95, y + drift)
            assert page.evaluate(
                """() => {socket.onmessage({data:'{"nonce":"1"}'});return window.last.velocity}"""
            ) == [0, -sign * 1.6]
            assert page.locator("#knob").inner_text() == "100%"
        page.mouse.up()
        assert page.evaluate("window.last.held===false")
        for _ in range(3):
            page.keyboard.press(key)
        page.keyboard.down(key)
        assert page.evaluate("velocity") == [0, -sign * 1.6]
        page.keyboard.up(key)
    assert not commands
    page.close()


def test_align_lost_scan_and_confirm(browser):
    page, commands, x, y = robot_page(browser)
    state = page.evaluate("state")
    state.update(
        mapping=False,
        saved=True,
        locating=True,
        pose=None,
        fault="Ищу положение",
        scan=[[0.6, 0]],
        scan_age=0.1,
    )
    page.route(
        "**/api/home",
        lambda r: r.fulfill(json=state) if r.request.method == "GET" else r.fallback(),
    )
    page.wait_for_function("state?.locating")
    assert page.locator("#initial").inner_text() == "Указать позицию"
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y - 62)

    def pixel(px, py):
        return page.evaluate(
            """([x,y])=>{const {ox,oy,k}=size(),d=devicePixelRatio;
        return Array.from(ctx.getImageData(Math.round((ox+x*k)*d), Math.round((oy-y*k)*d),1,1).data).slice(0,3)}""",
            [px, py],
        )

    assert pixel(0, 0.6) == [130, 232, 197]
    page.mouse.up()
    page.wait_for_timeout(450)
    assert pixel(0, 0.6) == [130, 232, 197]
    assert page.is_hidden("#go") and page.evaluate("routeTarget===null")
    k = page.evaluate("size().k")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 40, y)
    page.mouse.up()
    assert pixel(40 / k, 0.6) == [130, 232, 197]
    page.click("#turnCCW")
    assert page.evaluate("selected.yaw") == pytest.approx(math.radians(91))
    assert not commands
    state["scan_age"] = 0.7
    page.wait_for_function('$("initial").disabled')
    assert pixel(40 / k, 0.6) != [130, 232, 197]
    state["scan_age"] = 0.05
    page.wait_for_function('!$("initial").disabled')
    send(page, "#initial")
    assert len(commands) == 1 and commands[0]["op"] == "initial"
    assert commands[0]["p"] == pytest.approx([40 / k, 0], abs=0.01)
    assert commands[0]["yaw"] == pytest.approx(math.radians(91))
    page.close()


def test_approximate_pose_is_only_a_preview(browser):
    page, commands, x, y = robot_page(browser)
    state = page.evaluate("state")
    state.update(
        mapping=False,
        saved=True,
        locating=True,
        pose=None,
        map_session="test",
        cmd=[0, 0],
    )
    page.route(
        "**/api/home",
        lambda r: r.fulfill(json=state) if r.request.method == "GET" else r.fallback(),
    )
    page.wait_for_function("state?.map_session==='test'")
    queries = []

    def align(route):
        queries.append(parse_qs(urlsplit(route.request.url).query))
        if len(queries) == 2:
            route.fulfill(status=409, json={"detail": "Нет однозначного совпадения"})
        else:
            route.fulfill(json={"pose": [0.27, -0.21, 0.4], "session": "test"})

    page.route("**/api/align?*", align)
    page.mouse.click(x, y)
    page.wait_for_selector("#undoFit")
    assert "yaw" not in queries[0] and queries[0]["session"] == ["test"]
    assert page.evaluate("selected.p") == [0.27, -0.21]
    assert page.is_hidden("#go") and not commands
    page.click("#undoFit")
    assert not page.is_checked("#autoFit")
    assert page.evaluate("selected.p") == pytest.approx([0, 0], abs=0.01)
    page.check("#autoFit")
    page.wait_for_function('$("poseHint").textContent.includes("Нет однозначного")')
    assert page.evaluate("selected.p") == pytest.approx([0, 0], abs=0.01)
    page.mouse.move(x + 55, y)
    page.mouse.down()
    page.mouse.move(x + 55, y - 60)
    page.mouse.up()
    page.wait_for_selector("#undoFit")
    assert float(queries[-1]["yaw"][0]) == pytest.approx(math.pi / 2)
    assert not commands
    send(page, "#initial")
    assert commands == [{"op": "initial", "p": [0.27, -0.21], "yaw": 0.4}]
    page.close()


@pytest.mark.parametrize("mobile", [False, True])
def test_resume_paused_draft_from_map(browser, mobile):
    page, commands, x, y = robot_page(browser, mobile=mobile)
    state = page.evaluate("state")
    state.update(
        mapping=True,
        saved=False,
        scan_mismatch=True,
        pose=None,
        map_session="draft",
        draft_id="pause1",
        cmd=[0, 0],
        fault="Карта на паузе",
    )
    page.route(
        "**/api/home",
        lambda r: r.fulfill(json=state) if r.request.method == "GET" else r.fallback(),
    )
    page.route(
        "**/api/align?*",
        lambda r: r.fulfill(json={"pose": [0.36, 0.1, 0.79], "session": "draft"}),
    )
    page.wait_for_function("state?.draft_id==='pause1'")
    assert page.is_visible("#initial") and page.is_disabled("#save")
    if mobile:
        page.touchscreen.tap(x, y)
    else:
        page.click("#initial")
        page.mouse.click(x, y)
    page.wait_for_selector("#undoFit")
    assert page.locator("#initial").inner_text() == "Продолжить построение карты"
    assert not commands and page.is_hidden("#go")
    state["draft_id"] = "pause2"
    page.wait_for_function("state.draft_id==='pause2'")
    assert page.is_hidden("#poseHelp") and page.evaluate("selected===null")
    page.mouse.click(x, y)
    page.wait_for_selector("#undoFit")
    send(page, "#initial")
    assert commands == [
        {"op": "initial", "p": [0.36, 0.1], "yaw": 0.79, "draft_id": "pause2"}
    ]
    state.update(resuming=True)
    page.wait_for_function("state.resuming")
    assert page.is_hidden("#initial") and page.is_hidden("#explore")
    state.update(
        resuming=False,
        scan_mismatch=False,
        draft_id=None,
        pose=[0.36, 0.1, 0.79],
        fault=None,
    )
    page.wait_for_function("!state.scan_mismatch")
    assert (
        page.is_hidden("#initial")
        and page.is_enabled("#explore")
        and page.is_enabled("#save")
    )
    assert len(commands) == 1
    page.close()


@pytest.mark.parametrize("load", [False, True])
def test_restart_is_inline_and_keeps_tabs_interactive(browser, load):
    page, commands, _x, _y = robot_page(browser, mobile=load)
    page.set_default_timeout(6000)
    data = page.evaluate("state")
    data.update(map_session="one", mapping=True)
    ready = dict(data, map_session="two", mapping=not load)

    def home(r):
        if r.request.method == "GET":
            return r.fulfill(json=data)
        body = r.request.post_data_json
        commands.append(body)
        if body["op"] in ("reset", "load"):
            data.clear()
            data.update(
                restarting=True,
                operation=body["op"],
                progress=40,
                stage="Запускаю навигацию",
                map_id=body.get("id"),
            )
            return r.fulfill(json={"restarting": True})
        r.fulfill(json={})

    page.route("**/api/home", home)
    page.route(
        "**/api/maps",
        lambda r: r.fulfill(
            json={
                "current": None,
                "maps": [{"id": "floor-123", "name": "Дом", "created": 1797696010}],
            }
        ),
    )
    page.wait_for_function("state?.map_session==='one'")
    if load:
        page.click("#mapsToggle")
    button = ".loadMap" if load else "#resetMap"
    page.once("dialog", lambda d: d.accept())
    send(page, button)
    page.wait_for_function("restart?.progress===40")
    assert page.get_attribute(button, "aria-busy") == "true"
    assert page.locator(button).inner_text().endswith("40%")
    assert not page.evaluate('$("app").inert')
    assert page.is_disabled("#resetMap") and page.is_disabled("#explore")
    page.click('[data-tab="edit"]')
    assert page.is_disabled("#add") and page.is_disabled("#rooms")
    page.click('[data-tab="control"]')
    assert not page.evaluate("canDrive()")
    assert page.is_enabled("#sounds") and page.is_enabled("#stop")
    page.keyboard.press("ArrowUp")
    page.click('[data-tab="log"]')
    assert page.is_enabled("#light")
    data.update(progress=85, stage="Ожидаю лидар")
    page.wait_for_function("restart?.progress===85")
    page.click('[data-tab="ride"]')
    assert "85%" in page.locator(button).inner_text()
    assert len(commands) == 1
    data.clear()
    data.update(ready)
    page.wait_for_function("!restart && state?.map_session==='two'")
    assert page.is_enabled("#resetMap") and page.locator(".navProgress").count() == 0
    assert page.locator("#resetMap").inner_text() == "Сбросить карту"
    page.close()


def test_local_costmap_odom_rotation_and_toggle(browser):
    import base64

    page, commands, _, _ = robot_page(browser)
    try:
        # The bottom-left cell is lethal, the top row is free or unknown.
        data = dict(w=2, h=2, r=0.25, origin=[0, 0, 0],
                    cells=base64.b64encode(bytes([254, 50, 0, 255])).decode())
        page.route("**/api/local-costmap", lambda r: r.fulfill(json=data))
        page.route("**/api/home", lambda r: r.fulfill(json=dict(
            mode="idle", speed=[0, 0], pose=[0, 0, math.pi / 2], odom=[0, 0, 0],
            odom_age=0.02, light={}, scan=[[1, 0]], scan_age=0.01,
            items=[], events=[], plan=[],
            map=dict(w=100, h=100, r=0.05, origin=[-2.5, -2.5], revision="")
        )))
        page.wait_for_selector("#costKey")
        query = """() => {
            const {ox, oy, k} = size();
            const rgba = ctx.getImageData(ox - 0.125*k, oy - 0.125*k, 1, 1).data;
            return rgba[0] > 220 && rgba[1] < 100;
        }"""
        assert page.evaluate(query)
        page.click("#plus")
        assert page.evaluate(query)
        page.uncheck("#showCosts")
        assert not page.evaluate(query) and page.is_hidden("#costKey")
        assert commands == []
    finally:
        page.close()


def test_pid_and_settings(browser):
    page, commands, *_ = robot_page(browser)
    page.evaluate("""() => {
        window.sent = [];
        window.WebSocket = class {
            readyState = 1;
            constructor(url) { window.sent.push(url); }
            send(data) { window.sent.push(data); }
            close() { this.readyState = 3; }
        }
    }""")
    page.click('[data-tab="control"]')
    assert page.is_hidden("#sounds") and page.is_visible("#pidPanel")
    page.click("#pidPanel summary")
    page.wait_for_function("!!pidSocket")
    page.evaluate('pidSocket.onmessage({data: "SPD L=123.00 mm/s R=-87.00 mm/s "})')
    assert page.evaluate("samples.at(-1).slice(1)") == [123, -87, None, None]
    page.evaluate('pidSocket.onmessage({data: "SPD L=123.00 mm/s R=-87.00 mm/s REF L=150.00 R=-100.00"})')
    assert page.evaluate("samples.at(-1).slice(1)") == [123, -87, 150, -100]
    page.focus("#kp")
    page.keyboard.press("ArrowRight")
    assert page.evaluate("sent") == ["ws://robot.test/ws"]
    page.click("#pidApply")
    assert page.evaluate("sent[1]") == "SET_COEFF 1.2 1.3 0.01 0.65"
    page.evaluate('pidSocket.onmessage({data: "OK: Coefficients updated"})')
    assert "подтвердила" in page.inner_text("#pidMessage")
    page.click("#pidReset")
    assert page.input_value("#kp") == "1.1"
    for width in (393, 320):
        page.set_viewport_size({"width": width, "height": 840})
        page.wait_for_selector("#control #pidGraph")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.route("**/api/status", lambda r: r.fulfill(json={"cpu_percent": 23}))
    page.click('[data-tab="log"]')
    page.wait_for_function("!pidSocket && $('cpu').textContent === '23.0%'")
    assert page.is_hidden("#pidPanel") and page.is_visible("#sounds")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for action in ("reboot", "shutdown"):
        page.once("dialog", lambda d: d.dismiss())
        page.click("#" + action)
    send(page, "#find")
    assert commands == [{"op": "find"}]
    page.close()


def test_delete_card_confirmation(browser):
    page, commands, *_ = robot_page(browser, mobile=True)
    data = {"current": "floor-2", "maps": [
        {"id": "floor-1", "name": "Дом", "created": 123},
        {"id": "floor-2", "name": "Квартира", "created": 456},
    ]}
    page.route("**/api/maps", lambda r: r.fulfill(json=data))
    page.click("#mapsToggle")
    assert page.is_disabled(".active .deleteMap")
    page.once("dialog", lambda d: d.dismiss())
    page.click(".deleteMap:enabled")
    assert not commands
    data["maps"].pop(0)
    page.once("dialog", lambda d: d.accept())
    send(page, ".deleteMap:enabled")
    page.wait_for_function("document.querySelectorAll('.mapCard').length === 1")
    assert commands == [{"op": "delete_map", "id": "floor-1", "confirm": True}]
    page.close()
