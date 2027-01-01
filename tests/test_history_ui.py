"""History dialogs with local API responses only."""

import re

import pytest
import test_map_gestures
from test_map_gestures import pw, robot_page

history_browser = test_map_gestures.browser
NOW = 1_798_000_000


def history_page(browser, *, mobile=False, tab="Настройки"):
    page, _, _, _ = robot_page(
        browser,
        mobile=mobile,
        settings={
            "sounds": True,
            "light": {"auto": False},
            "auto_shutdown": True,
            "odom_age": 0.1,
            "battery_percent": 30,
            "voltage": 14.3,
        },
    )
    if mobile:
        page.set_viewport_size({"width": 320, "height": 720})
    data = {
        "now": NOW,
        "current": [30, 14.3, False],
        "since": NOW - 14400,
        "distance_m": 1234.5,
        "total_uptime_s": 14400,
        "sessions": [
            {"started_at": NOW - 14400, "uptime_s": 14400, "distance_m": 1234.5}
        ],
        "samples": [
            [NOW - 120, 29, 14.2, True],
            [NOW - 60, 31, 14.4, False],
            [NOW, 30, 14.3, False],
        ],
        "full_runtime_s": 12000,
        "remaining_s": 3600,
    }

    def history(route):
        assert route.request.method == "GET"
        route.fulfill(json=data)

    page.route("**/api/history", history)
    page.get_by_role("button", name=tab, exact=True).click()
    return page, data


@pytest.mark.parametrize("mobile, tab", [(False, "Карта"), (True, "Разметка")])
def test_header_battery_preserves_tab(history_browser, mobile, tab):
    page, _ = history_page(history_browser, mobile=mobile, tab=tab)
    power = page.locator("button#battery #power")
    pw.expect(power).to_have_text("30%")
    pw.expect(
        page.locator('#battery[title="14.30 В"], #power[title="14.30 В"]').first
    ).to_be_visible()
    if mobile:
        power.tap()
    else:
        power.click()
    dialog = page.locator("dialog#historyDialog:modal")
    pw.expect(dialog.locator("#historyTitle")).to_contain_text("Аккумулятор")
    pw.expect(dialog.locator("svg#batteryChart")).to_be_visible()
    pw.expect(dialog.locator("#batteryLevel")).to_have_text("30%")
    page.click("#closeHistory")
    pw.expect(page.locator("[data-tab].selected")).to_have_text(tab)
    page.close()


def test_history_dialogs(history_browser):
    page, _ = history_page(history_browser)
    pw.expect(page.locator("#systemStats").get_by_role("button")).to_have_count(2)
    page.click("#batteryHistoryButton")
    dialog = page.locator("dialog#historyDialog:modal")
    pw.expect(dialog.locator("#historyTitle")).to_contain_text("Аккумулятор")
    pw.expect(dialog.locator("#fullRuntime")).to_contain_text("3 ч 20 мин")
    pw.expect(dialog.locator("#batteryRemaining")).to_contain_text("1 ч")
    pw.expect(dialog.locator("svg#batteryChart")).to_be_visible()
    assert dialog.evaluate(
        "el => getComputedStyle(el, '::backdrop').backdropFilter.includes('blur(')"
    )
    page.keyboard.press("Escape")
    pw.expect(dialog).to_have_count(0)

    page.click("#uptimeHistoryButton")
    pw.expect(dialog.locator("#historyTitle")).to_contain_text("Время работы")
    pw.expect(dialog.locator("#totalUptime")).to_contain_text("4 ч")
    pw.expect(dialog.locator("#totalDistance")).to_contain_text(
        re.compile(r"1[.,]2\d*\s*км")
    )
    pw.expect(dialog.locator("#sessionList")).to_contain_text("4 ч")
    page.click("#closeHistory")
    pw.expect(dialog).to_have_count(0)
    page.close()


def test_history_empty_and_unavailable_on_small_phone(history_browser):
    page, data = history_page(history_browser, mobile=True)
    data.update(current=None, samples=[], full_runtime_s=None, remaining_s=None)
    page.tap("#batteryHistoryButton")
    dialog = page.locator("#historyDialog:modal")
    pw.expect(dialog).to_contain_text(
        re.compile("недостаточно данных|мало данных|собираем данные", re.IGNORECASE)
    )
    assert dialog.evaluate(
        "el => el.scrollWidth <= el.clientWidth + 1 && "
        "el.getBoundingClientRect().width <= innerWidth"
    )
    page.tap("#closeHistory")
    page.route(
        "**/api/history",
        lambda route: route.fulfill(status=503, json={"detail": "История недоступна"}),
    )
    page.tap("#uptimeHistoryButton")
    pw.expect(dialog).to_contain_text(
        re.compile("недоступ|не удалось|ошибка", re.IGNORECASE)
    )
    page.tap("#closeHistory")
    pw.expect(dialog).to_have_count(0)
    page.close()


def test_chart_period_and_readout_with_missing_data(history_browser):
    page, data = history_page(history_browser)
    data["samples"].insert(0, [NOW - 2 * 86400, 50, 15, False])
    data["breaks"] = [1]
    page.click("#batteryHistoryButton")
    pw.expect(page.locator("#batteryLevel")).to_have_text("30%")
    chart = page.locator("#batteryChart")
    pw.expect(chart.locator(":scope > circle")).to_have_count(1)
    page.click('[data-days="7"]')
    pw.expect(chart.locator(":scope > circle")).to_have_count(2)
    chart.focus()
    chart.press("ArrowLeft")
    pw.expect(page.locator("#historyPoint")).to_contain_text("31%")
    page.close()


def test_shutdown_warning_takes_priority_over_history(history_browser):
    settings = {"sounds": True, "auto_shutdown": True, "light": {"auto": False}}
    page, commands, *_ = robot_page(history_browser, settings=settings)
    page.route("**/api/history", lambda route: route.abort())
    page.get_by_role("button", name="Настройки").click()
    page.click("#uptimeHistoryButton")
    pw.expect(page.locator("#historyDialog")).to_be_visible()
    settings.update(shutdown_id="alarm-one", shutdown_in=60)
    pw.expect(page.locator("#shutdownDialog:modal")).to_be_visible()
    pw.expect(page.locator("#historyDialog")).to_be_hidden()
    assert commands == []
    page.close()
