"""Optional real browser test. Run separately with Playwright and Chromium installed."""

import os
import socket
import threading
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright


@pytest.fixture
def workbench(monkeypatch, warehouse_service):
    if port := os.getenv("BROWSER_VLLM_PORT"):
        monkeypatch.setenv("LLM_URL", f"http://127.0.0.1:{int(port)}/v1")
        monkeypatch.setenv("LLM_MODEL", "stockpilot")
        monkeypatch.setenv("RETRIEVAL", "hybrid")
    if milvus := os.getenv("BROWSER_MILVUS_PORT"):
        monkeypatch.setenv("MILVUS_URI", f"http://127.0.0.1:{int(milvus)}")
        monkeypatch.setenv("MCP_SIDECAR", "1")
        monkeypatch.setenv("RETRIEVAL", "hybrid")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config("stockpilot.api:app", log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 30
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    pytest.fail("FastAPI 启动失败")
                sleep(0.05)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}/"
        finally:
            server.should_exit = True
            thread.join(timeout=15)


def test_ui(workbench, warehouse_service):
    import sqlite3

    with sync_playwright() as pw:
        b = pw.chromium.launch()
        p = b.new_page(viewport={"width": 1440, "height": 1050})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
        full = bool(os.getenv("BROWSER_VLLM_PORT"))
        p.set_default_timeout(90000 if full else 8000)
        p.goto(workbench + "#home")

        def button(name):
            p.get_by_role("button", name=name, exact=True).first.click()

        def ask(q):
            p.locator("textarea").fill(q)
            p.locator("textarea").press("Enter")

        def contains(t):
            expect(p.locator(".summary")).to_contain_text(t, timeout=90000 if full else 9000)

        if not full:
            button("调拨中心")
            button("限时补货试算")
            button("自有 CSV")
            with p.expect_download() as template:
                button("下载 CSV 模板")
            p.locator("input[type=file]").set_input_files(
                {"name": "stock.csv", "mimeType": "text/csv", "buffer": template.value.path().read_bytes()}
            )
            button("计算按期补货量")
            expect(p.locator(".estimate-summary b")).to_have_text(["102 件", "97 件", "5 件"])
            expect(p.get_by_text("生成首笔建议", exact=False)).to_have_count(0)
            with p.expect_download() as sheet:
                button("导出试算单")
            assert "待核实，未审批" in sheet.value.path().read_text(encoding="utf-8-sig")
            assert p.request.get(workbench + "api/workspace").json()["tasks"] == []
            for width in (320, 390, 768, 1280):
                p.set_viewport_size({"width": width, "height": 840})
                assert p.evaluate("document.documentElement.scrollWidth") <= width
            button("工作台库存")
            p.get_by_label("调入仓与商品").select_option("HZSKU-1001")
            for warehouse, hours in (("广州仓", 12), ("上海仓", 30), ("北京仓", 24)):
                p.get_by_label(warehouse + "到货小时").fill(str(hours))
            button("计算按期补货量")
            expect(p.locator(".estimate-summary b")).to_have_text(["102 件", "97 件", "5 件"])
            p.get_by_label("到货期限（小时）").fill("30")
            expect(p.locator(".estimate-report")).to_have_count(0)
            button("计算按期补货量")
            expect(p.locator(".estimate-summary b")).to_have_text(["102 件", "102 件", "0 件"])
            p.get_by_label("到货期限（小时）").fill("24")
            button("计算按期补货量")
            button("生成首笔建议 · 广州仓 50 件")
            contains("50 件")
            expect(p.locator(".question").last).to_contain_text("审批时请复核时效")
            button("驳回")
            button("确认驳回")
            contains("未变动")
            button("库存总览")
            p.set_viewport_size({"width": 1440, "height": 1050})
            button("新建调拨")
            button("采购前核查")
            contains("内部库存可覆盖 102 件")
            expect(p.locator(".ai-numbers b")).to_have_text(["102 件", "102 件", "0 件", "100 件"])
            expect(p.get_by_text("审批并发货", exact=True)).to_have_count(0)
            p.locator(".purchase-cost summary").click()
            for label, value in (("外采到仓价", "12.00"), ("补回成本", "10.50"), ("调拨运杂费", "80")):
                p.get_by_label(label).fill(value)
            expect(p.locator(".purchase-cost output")).to_contain_text("调拨预计少支出 70.00 元")
            p.get_by_label("调拨运杂费").fill("190")
            expect(p.locator(".purchase-cost output")).to_contain_text("外采预计少支出 40.00 元")
            for width in (320, 390, 1440):
                p.set_viewport_size({"width": width, "height": 960})
                assert p.evaluate("document.documentElement.scrollWidth") <= width
            button("复核并申请 100 件")
            contains("建议从上海仓")
            button("驳回")
            button("确认驳回")
            contains("未变动")
            button("库存总览")

        p.get_by_label("仓库", exact=True).select_option("HZ")
        p.get_by_label("搜索库存").fill("1001")
        expect(p.locator("tbody tr")).to_have_count(1)
        with p.expect_download() as dl:
            button("导出 CSV")
        assert dl.value.suggested_filename.endswith(".csv")
        button("调拨建议")
        contains("100 件")
        p.screenshot(path=".runtime/approval-full.png" if full else ".runtime/approval.png")
        if full:
            state = p.request.get(workbench + "api/workspace").json()
            task = p.request.get(workbench + "api/tasks/" + state["tasks"][0]["id"]).json()
            assert task["result"]["rules"]["mode"] == "hybrid"
            assert task["result"]["origin"].startswith("Qwen3")

        p.locator(".ai-cites button").first.click()
        expect(p.locator(".ai-highlight")).to_be_visible()
        p.get_by_role("button", name="执行过程").click()
        expect(p.locator(".ai-inspect ol")).to_contain_text("按制度选仓")
        p.reload()
        button("审批并发货")
        button("确认发货")
        contains("已发货")
        button("调拨中心")
        button("确认签收")
        button("确认入库")
        expect(p.locator("tbody tr").first).to_contain_text("已签收")
        button("智能问数")
        ask("杭州仓 SKU-1001 的可用量")
        contains("118 件")
        p.locator("summary").first.click()
        expect(p.locator("pre").first).to_contain_text("SELECT")
        button("结果表格")
        expect(p.locator(".ai-query tbody")).to_contain_text("118")
        with p.expect_download() as report:
            button("导出问数结果")
        assert report.value.suggested_filename.endswith(".csv")
        button("条形图")
        ask("那上海仓呢？")
        contains("182 件")
        expect(p.locator(".ai-past")).to_contain_text("118 件")
        p.keyboard.press("Control+k")
        p.get_by_placeholder("搜索问题、商品或仓库").fill("的可用量")
        p.locator(".ai-find>button").first.click()
        contains("118 件")
        button("新会话")
        p.get_by_label("插入仓库").select_option(label="北京仓")
        p.get_by_label("插入商品").select_option("SKU-1003")
        assert "北京仓 SKU-1003" in p.locator("textarea").input_value()
        button("制度知识库")
        button("v1.0")
        button("询问此版本调拨上限")
        contains("60 件")
        button("新会话")
        ask("帮我调拨")
        contains("补充")
        ask("杭州仓 SKU-1001")
        contains("2 件")
        button("驳回")
        button("确认驳回")
        contains("未变动")
        p.set_viewport_size({"width": 390, "height": 844})
        for key, name in [
            ("home", "库存总览"),
            ("inventory", "库存明细"),
            ("transfers", "调拨中心"),
            ("assistant", "智能助手"),
            ("policies", "制度知识库"),
            ("history", "任务记录"),
        ]:
            p.goto(workbench + "#" + key)
            expect(p.locator("h1")).to_have_text(name)
            assert p.evaluate("document.documentElement.scrollWidth") <= 390, name
        p.goto(workbench + "#home")
        p.get_by_label("向库存助手提问").fill("按仓库统计可用库存")
        button("提交问题")
        expect(p.locator(".ai-bars>div")).to_have_count(5, timeout=90000 if full else 9000)
        button("任务详情")
        expect(p.locator(".ai-inspect")).to_be_visible()
        assert p.evaluate("document.documentElement.scrollWidth") <= 390
        button("收起详情")
        p.set_viewport_size({"width": 1440, "height": 1050})
        p.get_by_title("运行配置").click()
        expect(p.locator(".service-line.ok").first).to_be_visible()
        expect(p.locator(".service-line.error")).to_have_count(0)
        if os.getenv("BROWSER_MILVUS_PORT"):
            expect(p.locator(".services")).to_contain_text("Milvus Standalone")
            expect(p.locator(".services")).to_contain_text("Streamable HTTP")
        button("核对仓储台账")
        expect(p.get_by_text("核对 80 条库存，差异 0 条", exact=True)).to_be_visible()
        with sqlite3.connect(warehouse_service) as c:
            assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
            assert dict(
                c.execute(
                    "SELECT wh,on_hand-reserved FROM inventory WHERE sku='SKU-1001' AND wh IN ('HZ','SH')"
                )
            ) == {"HZ": 118, "SH": 182}
        assert not errors
        b.close()


def test_care_ui(workbench):
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1380, "height": 980})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
        page.on("dialog", lambda dialog: dialog.accept())
        page.set_default_timeout(12000)
        page.goto(workbench)

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        expect(page.get_by_label("客户描述")).to_be_visible()
        page.get_by_label("订单商品").select_option("SO-1001-1")
        click("挂衣服的铁棍少了一根")
        click("创建并核对配件")
        expect(page.get_by_role("button", name="核实并申请补发")).to_be_disabled()
        for width in (320, 390, 768, 1280):
            page.set_viewport_size({"width": width, "height": 890})
            assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator(".cs-parts button").filter(has_text="P201").click()
        panel = page.get_by_role("region", name="补发核查")
        click("查看建议")
        expect(panel).to_contain_text("申请补1件")
        expect(panel).to_contain_text("GRPO")
        expect(panel).not_to_contain_text("规则对照")
        click("对照规则")
        expect(panel).to_contain_text("规则对照")
        expect(panel).to_contain_text("GRPO")
        page.locator(".cs-parts button").filter(has_text="P203").click()
        expect(panel).not_to_contain_text("申请补1件")
        page.get_by_label("累计数量").fill("3")
        expect(panel).to_contain_text("RL 仅支持")
        expect(panel).not_to_contain_text("GRPO")
        click("按规则核查")
        expect(panel).to_contain_text("规则核查 · 申请补3件")
        expect(panel.get_by_role("button", name="对照规则")).to_have_count(0)
        page.locator(".cs-parts button").filter(has_text="P201").click()
        click("核实并申请补发")
        click("批准补发")
        click("确认分配库存")
        page.get_by_placeholder("补发运单号").fill("YT900")
        click("登记发货")
        click("登记补发签收")
        expect(page.get_by_role("status")).to_contain_text("工单完成")
        page.reload()
        expect(page.get_by_role("status")).to_contain_text("工单完成")
        page.get_by_text("质量分析", exact=True).click()
        expect(page.locator("button.cs-rank")).to_have_count(2)
        click("近30天各仓库缺件率趋势")
        expect(page.locator(".cs-trend canvas")).to_be_visible()
        page.get_by_text("查看分期数值", exact=True).click()
        expect(page.locator(".cs-series").first).to_be_visible()
        click("上月各仓库总补发成本")
        expect(page.get_by_text("总补发成本", exact=True)).to_be_visible()
        click("近30天各仓库缺件率")
        expect(page.get_by_text("缺件补发率", exact=True)).to_be_visible()
        click("按型号呢")
        expect(page.locator(".cs-rank").filter(has_text="WD-01 · V2")).to_be_visible()
        page.locator(".cs-report .cs-row").first.click()
        expect(page.get_by_role("status")).to_contain_text("工单完成")
        page.get_by_text("历史回放", exact=True).click()
        expect(page.get_by_text("暂无历史订单", exact=True)).to_be_visible()
        page.get_by_text("库存调拨", exact=True).click()
        expect(page.get_by_role("button", name="库存总览", exact=True)).to_be_visible()
        assert not errors
        b.close()


def test_diagnosis_ui(workbench):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 1020})
        page.set_default_timeout(18000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
        page.goto(workbench)
        page.get_by_label("订单商品").select_option("SO-1001-1")

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        click("柜门不齐，合页是不是发错了？")
        click("开始排查")
        expect(page.locator(".cs-citation")).to_contain_text("第 9 页", timeout=18000)
        page.locator(".cs-citation summary").click()
        expect(page.locator(".cs-citation blockquote")).to_contain_text("底座")
        page.reload()
        expect(page.locator(".cs-citation")).to_contain_text("第 9 页")
        for width in (320, 390, 768, 1360):
            page.set_viewport_size({"width": width, "height": 1060})
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            if width in (390, 1360):
                page.screenshot(path=f".runtime/diagnosis-{width}.png", full_page=True)
        click("清空对话")
        page.get_by_label("客户描述").fill("左侧挂衣杆装不下，实测90厘米，是不是发错了？")
        click("开始排查")
        expect(page.locator(".cs-diagnosis")).to_contain_text("本单应发 B 箱 P201")
        expect(page.locator(".cs-citation")).to_contain_text("第 6 页")
        expect(page.get_by_role("button", name="转错件工单")).to_have_count(0)
        click("清空对话")
        page.get_by_label("客户描述").fill("缺了挂衣杆")
        click("开始排查")
        expect(page.locator(".cs-diagnosis")).to_contain_text("待补充", timeout=18000)
        page.get_by_label("补充或更正").fill("右侧的")
        click("继续排查")
        expect(page.locator(".cs-diagnosis")).to_contain_text("P202", timeout=18000)
        click("转缺件工单")
        page.locator(".cs-prior > summary").click()
        expect(page.locator(".cs-prior")).to_contain_text("P202")
        expect(page.get_by_role("button", name="核实并申请补发")).to_be_disabled()
        assert not errors, errors
        browser.close()


def test_followup_ui(workbench):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 390, "height": 960})
        page.goto(workbench)
        page.get_by_label("订单商品").select_option("SO-1002-1")
        page.get_by_label("客户描述").fill("只收到A箱，挂衣杆没收到，可能漏发了吗？")
        page.get_by_role("button", name="开始排查").click()
        expect(page.locator(".cs-followups")).to_contain_text("等 B 箱签收")
        page.evaluate("sessionStorage.clear()")
        page.reload()
        page.locator(".cs-followups button").click()
        expect(page.locator(".cs-diagnosis")).to_contain_text("B 箱尚未签收")
        page.on("dialog", lambda dialog: dialog.accept())
        page.get_by_role("button", name="登记签收").click()
        expect(page.locator(".cs-followups")).to_contain_text("待回访", timeout=12000)
        expect(page.locator(".cs-diagnosis")).to_contain_text("实收数量", timeout=12000)
        expect(page.get_by_role("button", name="转缺件工单")).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.get_by_role("button", name="配件已找到，结束跟进").click()
        expect(page.locator(".cs-followups")).to_have_count(0)
        expect(page.locator(".cs-diagnosis")).to_contain_text("跟进结束")
        browser.close()


def test_investigation_ui(workbench):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 980})
        requests, errors = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request", lambda r: requests.append(r.post_data_json) if r.url.endswith("/investigate") else None
        )
        page.goto(workbench + "#care-analysis")
        panel = page.get_by_role("region", name="缺件投诉调查")
        run = panel.get_by_role("button", name="调查缺件投诉")
        expect(run).to_be_visible()
        expect(page.get_by_text("缺件补发率", exact=True)).to_be_visible()
        assert not requests
        run.click()
        expect(panel).to_contain_text("P201", timeout=30000)
        assert requests[0]["plan"]["metric"] == "reported" and "bucket" not in requests[0]
        panel.locator("summary").click()
        expect(panel.locator("ol")).to_contain_text("追查补发配件")
        for width in (320, 390, 768, 1360):
            page.set_viewport_size({"width": width, "height": 980})
            assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator("button.cs-rank").filter(has_text="杭州仓").click()
        expect(run).to_be_visible()
        expect(panel).not_to_contain_text("P201")
        expect(panel).to_contain_text("杭州仓")
        run.click()
        expect(panel).to_contain_text("P201", timeout=30000)
        assert len(requests) == 2 and requests[1]["bucket"] == "杭州仓"
        page.get_by_role("button", name="按型号看缺件投诉率").click()
        expect(run).to_be_visible()
        expect(panel).not_to_contain_text("杭州仓")
        assert len(requests) == 2
        page.locator("button.cs-rank").filter(has_text="WD-01 · V2").click()
        run.click()
        link = panel.get_by_role("link").first
        expect(link).to_be_visible(timeout=30000)
        assert requests[-1]["plan"]["dimension"] == "model" and requests[-1]["bucket"] == "WD-01 · V2"
        ticket = link.inner_text()
        link.click()
        expect(page).to_have_url(workbench + "#care/" + ticket)
        expect(page.get_by_role("status")).to_be_visible()
        assert not errors
        browser.close()
