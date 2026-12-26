"""Runs without OpenSearch or a model: both are replaced with small fakes."""
import sys, types, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import checks
CAT = [dict(id="a", title="Bosch Brake Pads for 2012-2014 Acura TSX", brand="Bosch", bullets="Quiet", description=""),
       dict(id="b", title="Acme Brake Pads for 2006-2015 Honda Civic", brand="Acme", bullets="2 pads", description="")]
fake = types.ModuleType("search"); fake.search = lambda q, k=10, w=5, brand=None, **_: [dict(h) for h in CAT if not brand or h["brand"].lower() == brand.lower()]
fake.known_brands = lambda: ["bosch", "acme"]
sys.modules["search"] = fake
llm = types.ModuleType("llm"); llm.chat = None; sys.modules["llm"] = llm
import agent
def wire(monkeypatch, understand, texts=("ok",)):
    u, t = iter(understand), iter(texts)
    monkeypatch.setattr(agent, "chat", lambda sys_, user, n, schema=None: dict(dict(product="", brand="", vehicle=""), **next(u)) if schema else next(t))
def test_years_and_fit():
    assert 2012 in checks.years("16-07 CR-V") and checks.fits("Fits Honda: 16-07 CR-V, 15-06 Civic", "2012 Honda Civic")
    assert not checks.fits("Pads for 2012-2014 Acura TSX; 2011-2012 Honda Accord", "2012 Honda Civic")
def test_false_promises():
    f = lambda r, flags, v="2012 Honda Civic": bool(checks.false_promises(r, v, flags))
    assert f("[1] is suitable for your vehicle.", [False]) and not f("[1] is suitable for your vehicle.", [True])
    assert f("[3] fits your 03 Dodge Ram.", [True, True, False], "03 Dodge Ram") and not f("Please confirm it fits your vehicle.", [False])
    assert f("[2] is the recommended part for your 06 Civic.", [True, False])
def test_vehicle_year_may_be_expanded_but_not_invented():
    assert checks.same_vehicle("2004 Mazda 3", "tie rod end for my 04 mazda 3") and not checks.same_vehicle("2005 Mazda 3", "tie rod end for my 04 mazda 3")
    assert not checks.same_vehicle("2004 Mazda CX-5", "tie rod for my 04 mazda")
def test_unsupported():
    src = "Pads for 2010-2015 Civic, ceramic"
    assert checks.unsupported("Ceramic pads for the 2012 Civic", src) == []
    assert checks.unsupported("Pads with a lifetime warranty, 4 pack", src) == ["number 4", "claim 'warranty'", "claim 'lifetime'"]
def test_memory_across_turns(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads", vehicle="2012 Honda Civic"), dict(intent="shop", brand="Bosch")], ["x", "x"]); g = agent.build_graph()
    s = agent.say(g, "1", "brake pads for my 2012 Honda Civic"); assert s["hits"][0]["id"] == "b"
    s = agent.say(g, "1", "only Bosch"); assert (s["product"], s["vehicle"], [h["id"] for h in s["hits"]]) == ("brake pads", "2012 Honda Civic", ["a"])
def test_sessions_are_separate(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads"), dict(intent="off_topic")]); g = agent.build_graph()
    agent.say(g, "1", "brake pads"); assert "product" not in agent.say(g, "2", "laptop")
def test_invented_values_are_dropped(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads", brand="Brembo")]); assert agent.say(agent.build_graph(), "1", "brake pads")["brand"] == ""
def test_fit_guard(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads", brand="Bosch", vehicle="2012 Honda Civic")], ["[1] is suitable for your vehicle."])
    s = agent.say(agent.build_graph(), "1", "Bosch brake pads for my 2012 Honda Civic"); assert "does not name your vehicle" in s["reply"] and "suitable" in s["draft"]
def test_copy_loop_revises_then_stops(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads"), dict(intent="write_copy")], ["x", "Lifetime warranty", "Quiet pads"]); g = agent.build_graph()
    agent.say(g, "1", "brake pads"); s = agent.say(g, "1", "write a description for the first one"); assert (s["reply"], s["tries"]) == ("Quiet pads", 2)
    wire(monkeypatch, [dict(intent="shop", product="brake pads"), dict(intent="write_copy")], ["x"] + ["Lifetime warranty"] * 3); g = agent.build_graph()
    agent.say(g, "1", "brake pads"); s = agent.say(g, "1", "write a description for the first one"); assert s["tries"] == 3 and "needs a person" in s["reply"]
def test_brand_filed_as_product_is_corrected(monkeypatch):
    wire(monkeypatch, [dict(intent="shop", product="brake pads"), dict(intent="shop", product="Bosch")], ["x", "x"]); g = agent.build_graph()
    agent.say(g, "1", "brake pads"); s = agent.say(g, "1", "show me only Bosch ones"); assert (s["product"], s["brand"]) == ("brake pads", "bosch")
def test_years_that_differ_by_model_are_blocked():
    src = "Fits Silverado 2003-2007, Trailblazer 2004-2009"
    assert any("model years" in b for b in checks.unsupported("Fits Silverado and Trailblazer 2003-2007", src))
    assert checks.unsupported("Fits Silverado and Trailblazer", src) == [] and checks.unsupported("Fits 2012 Civic", "Fits 2010-2015 Civic") == []
def test_vehicle_match_does_not_outrank_the_part():
    assert checks.is_part("Bosch Wiper Blade Set", "wiper blades") and not checks.is_part("Floor Liners for 2012 Honda Civic", "wiper blades")
    assert checks.is_part("Window Regulator for Passat", "window regulator without motor")
