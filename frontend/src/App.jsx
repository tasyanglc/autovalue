import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CircleMarker, MapContainer, Popup, TileLayer, ZoomControl } from "react-leaflet";
import "leaflet/dist/leaflet.css";

const API_BASE = "https://autovalue-xot5.vercel.app/api" ?? "http://localhost:8000/api";
const money = (value) => value == null
  ? "—"
  : new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(value);
const number = (value) => value == null
  ? "—"
  : new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(value);
const stateName = (value) => value ? value.toUpperCase() : "—";

const manufacturerNames = {
  "alfa-romeo": "Alfa Romeo",
  "aston-martin": "Aston Martin",
  bmw: "BMW",
  gmc: "GMC",
  "harley-davidson": "Harley-Davidson",
  "land rover": "Land Rover",
  "mercedes-benz": "Mercedes-Benz",
  mini: "MINI",
  ram: "RAM",
};

const optionTranslations = {
  condition: {
    excellent: "Excellent",
    fair: "Fair",
    good: "Good",
    "like new": "Like New",
    new: "New",
    salvage: "Salvage",
    unknown: "Not Specified",
  },
  cylinders: {
    "3 cylinders": "3 Cylinders",
    "4 cylinders": "4 Cylinders",
    "5 cylinders": "5 Cylinders",
    "6 cylinders": "6 Cylinders",
    "8 cylinders": "8 Cylinders",
    "10 cylinders": "10 Cylinders",
    "12 cylinders": "12 Cylinders",
    other: "Other",
  },
  fuel: { gas: "Gas", diesel: "Diesel", hybrid: "Hybrid", electric: "Electric", other: "Other" },
  title_status: {
    clean: "Clean",
    lien: "Lien",
    missing: "Missing",
    "parts only": "Parts Only",
    rebuilt: "Rebuilt",
    salvage: "Salvage",
  },
  transmission: { automatic: "Automatic", manual: "Manual", other: "Other" },
  drive: { fwd: "Front-Wheel Drive", rwd: "Rear-Wheel Drive", "4wd": "Four-Wheel Drive" },
  type: {
    sedan: "Sedan",
    suv: "SUV",
    truck: "Truck",
    pickup: "Pickup",
    coupe: "Coupe",
    hatchback: "Hatchback",
    van: "Van",
    wagon: "Wagon",
    convertible: "Convertible",
    bus: "Bus",
    "mini-van": "Minivan",
    offroad: "Off-Road",
    other: "Other",
  },
  paint_color: {
    white: "White",
    black: "Black",
    silver: "Silver",
    grey: "Gray",
    blue: "Blue",
    red: "Red",
    brown: "Brown",
    custom: "Custom",
    green: "Green",
    orange: "Orange",
    purple: "Purple",
    yellow: "Yellow",
  },
  seller_type: { dealer: "Dealer", owner: "Owner" },
};

function optionLabel(field, value) {
  const normalized = String(value).toLowerCase();
  const translationField = field === "body_type" ? "type" : field;
  if (translationField === "manufacturer" && manufacturerNames[normalized]) {
    return manufacturerNames[normalized];
  }
  if (normalized === "unknown") return "Not Specified";
  return optionTranslations[translationField]?.[normalized]
    ?? normalized.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Unable to connect to the backend. Please make sure the API service is running.");
  }
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(typeof payload.detail === "string" ? payload.detail : "The request could not be processed.");
  }
  return payload;
}

function initialForm(metadata) {
  const manufacturers = metadata?.manufacturers ?? [];
  const manufacturer = manufacturers.includes("toyota") ? "toyota" : manufacturers[0] ?? "";
  const models = metadata?.models_by_manufacturer?.[manufacturer] ?? [];
  const choose = (key, fallback) => metadata?.categorical_options?.[key]?.includes(fallback)
    ? fallback
    : metadata?.categorical_options?.[key]?.[0] ?? "";
  return {
    manufacturer,
    model: models.includes("camry") ? "camry" : models[0] ?? "",
    year: metadata?.numeric_ranges?.year?.default ?? 2019,
    odometer: metadata?.numeric_ranges?.odometer?.default ?? 55000,
    condition: choose("condition", "good"),
    cylinders: choose("cylinders", "4 cylinders"),
    fuel: choose("fuel", "gas"),
    title_status: choose("title_status", "clean"),
    transmission: choose("transmission", "automatic"),
    drive: choose("drive", "fwd"),
    type: choose("type", "sedan"),
    paint_color: choose("paint_color", "silver"),
    seller_type: choose("seller_type", "dealer"),
    image_count: 10,
    delivery_available: 0,
    odometer_broken: 0,
    odometer_rolled_over: 0,
    title: "",
  };
}

export default function App() {
  const [tab, setTab] = useState("simulator");
  const [metadata, setMetadata] = useState(null);
  const [form, setForm] = useState(null);
  const [simulation, setSimulation] = useState(null);
  const [simulationError, setSimulationError] = useState("");
  const [loadingSimulation, setLoadingSimulation] = useState(false);
  const [previousPrice, setPreviousPrice] = useState(null);
  const [askingPrice, setAskingPrice] = useState("");
  const [metadataError, setMetadataError] = useState("");
  const [marketFilters, setMarketFilters] = useState({
    manufacturer: "",
    state: "",
    min_year: 2015,
    max_year: 2026,
    body_type: "",
  });
  const [market, setMarket] = useState(null);
  const [marketError, setMarketError] = useState("");
  const [loadingMarket, setLoadingMarket] = useState(false);

  useEffect(() => {
    let active = true;
    request("/metadata")
      .then((result) => {
        if (!active) return;
        setMetadata(result);
        setForm(initialForm(result));
        setMarketFilters((current) => ({ ...current, max_year: result.numeric_ranges.year.max }));
      })
      .catch((error) => {
        if (active) setMetadataError(error.message);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!form) return undefined;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoadingSimulation(true);
      setSimulationError("");
      try {
        const result = await request("/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(form),
          signal: controller.signal,
        });
        setPreviousPrice((current) => simulation?.valuation?.estimated_price ?? current);
        setSimulation(result);
      } catch (error) {
        if (error.name !== "AbortError") setSimulationError(error.message);
      } finally {
        if (!controller.signal.aborted) setLoadingSimulation(false);
      }
    }, 400);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [form]);

  const marketQuery = useMemo(() => {
    const query = new URLSearchParams();
    Object.entries(marketFilters).forEach(([key, value]) => {
      if (value !== "" && value != null) query.set(key, value);
    });
    return query.toString();
  }, [marketFilters]);

  useEffect(() => {
    if (tab !== "market") return undefined;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoadingMarket(true);
      setMarketError("");
      try {
        setMarket(await request(`/market-overview?${marketQuery}`, { signal: controller.signal }));
      } catch (error) {
        if (error.name !== "AbortError") setMarketError(error.message);
      } finally {
        if (!controller.signal.aborted) setLoadingMarket(false);
      }
    }, 150);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [tab, marketQuery]);

  function updateForm(event) {
    const { name, value, type, checked } = event.target;
    const nextValue = type === "checkbox" ? Number(checked) : ["year", "odometer", "image_count"].includes(name) ? Number(value) : value;
    setForm((current) => {
      if (!current) return current;
      if (name === "manufacturer") {
        return { ...current, manufacturer: value, model: metadata?.models_by_manufacturer?.[value]?.[0] ?? "" };
      }
      return { ...current, [name]: nextValue };
    });
  }

  function resetForm() {
    setForm(initialForm(metadata));
    setAskingPrice("");
    setPreviousPrice(null);
  }

  function randomizeForm() {
    const choose = (items) => items?.[Math.floor(Math.random() * items.length)] ?? "";
    const manufacturer = choose(metadata.manufacturers);
    const current = initialForm(metadata);
    const yearRange = metadata.numeric_ranges.year;
    const odometerRange = metadata.numeric_ranges.odometer;
    setForm({
      ...current,
      manufacturer,
      model: choose(metadata.models_by_manufacturer[manufacturer]),
      year: Math.round(yearRange.min + Math.random() * (yearRange.max - yearRange.min)),
      odometer: Math.round((Math.random() * odometerRange.max) / 1000) * 1000,
      condition: choose(metadata.categorical_options.condition),
      cylinders: choose(metadata.categorical_options.cylinders),
      fuel: choose(metadata.categorical_options.fuel),
      title_status: choose(metadata.categorical_options.title_status),
      transmission: choose(metadata.categorical_options.transmission),
      drive: choose(metadata.categorical_options.drive),
      type: choose(metadata.categorical_options.type),
      paint_color: choose(metadata.categorical_options.paint_color),
      seller_type: choose(metadata.categorical_options.seller_type),
    });
  }

  const estimate = simulation?.valuation?.estimated_price;
  const classification = simulation?.classification;
  const delta = previousPrice != null && estimate != null ? estimate - previousPrice : null;
  const deal = askingPrice && estimate
    ? Number(askingPrice) <= estimate * 0.9
      ? { label: "Below Market", tone: "good", difference: estimate - Number(askingPrice) }
      : Number(askingPrice) <= estimate * 1.1
        ? { label: "Fair Market Price", tone: "fair", difference: estimate - Number(askingPrice) }
        : { label: "Above Market", tone: "bad", difference: estimate - Number(askingPrice) }
    : null;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top"><span className="brand-mark">A</span><span>AutoValue</span></a>
        <div className="topbar-meta"><span className="market-label">UNITED STATES USED-CAR MARKET</span><span className="live-dot" /> DATA-DRIVEN INSIGHTS</div>
      </header>
      <nav className="tabs" aria-label="Dashboard navigation">
        <button className={tab === "simulator" ? "active" : ""} onClick={() => setTab("simulator")}>Vehicle Valuation</button>
        <button className={tab === "market" ? "active" : ""} onClick={() => setTab("market")}>Market Insights</button>
      </nav>

      {metadataError && <p className="notice error-notice">Unable to load vehicle metadata: {metadataError}</p>}
      {!metadata && !metadataError && <p className="notice">Loading vehicle options…</p>}
      {metadata && tab === "simulator" && (
        <div className="simulator-layout">
          <aside className="control-panel">
            <div className="panel-title">
              <div><p className="eyebrow">VALUATION WORKSPACE</p><h1>Vehicle Information</h1></div>
              <button className="icon-reset" title="Reset form" onClick={resetForm}>↻</button>
            </div>
            <div className="quick-actions">
              <button onClick={resetForm}>Reset Form</button>
              <button onClick={randomizeForm}>Load Sample Vehicle <span>✦</span></button>
            </div>
            <form className="vehicle-form" onSubmit={(event) => event.preventDefault()}>
              <InputGroup title="Vehicle Information">
                <SelectField label="Make" name="manufacturer" value={form.manufacturer} onChange={updateForm} options={metadata.manufacturers} searchable />
                <SelectField label="Model" name="model" value={form.model} onChange={updateForm} options={metadata.models_by_manufacturer[form.manufacturer] ?? []} searchable disabled={!form.manufacturer} />
                <div className="field full-field">
                  <div className="field-heading"><label htmlFor="year-slider">Model Year</label><input id="year-number" name="year" type="number" min={metadata.numeric_ranges.year.min} max={metadata.numeric_ranges.year.max} value={form.year} onChange={updateForm} /></div>
                  <input id="year-slider" name="year" type="range" min={metadata.numeric_ranges.year.min} max={metadata.numeric_ranges.year.max} value={form.year} onChange={updateForm} />
                </div>
                <SelectField label="Body Style" name="type" value={form.type} onChange={updateForm} options={metadata.categorical_options.type} />
                <label className="field full-field">
                  <span>Listing Title <small>(optional)</small></span>
                  <input
                    className="text-input"
                    name="title"
                    type="text"
                    placeholder={`Example: ${form.year} ${form.manufacturer} ${form.model}`}
                    value={form.title}
                    onChange={updateForm}
                  />
                </label>
              </InputGroup>
              <InputGroup title="Vehicle Specifications & Usage">
                <div className="field full-field">
                  <div className="field-heading"><label htmlFor="odometer-slider">Mileage</label><div className="number-with-unit"><input id="odometer-number" name="odometer" type="number" min="0" max="300000" step="1000" value={form.odometer} onChange={updateForm} /><span>miles</span></div></div>
                  <input id="odometer-slider" name="odometer" type="range" min="0" max="300000" step="1000" value={form.odometer} onChange={updateForm} />
                  <div className="range-labels"><span>0 miles</span><span>300,000 miles</span></div>
                </div>
                <SelectField label="Transmission" name="transmission" value={form.transmission} onChange={updateForm} options={metadata.categorical_options.transmission} />
                <SelectField label="Fuel Type" name="fuel" value={form.fuel} onChange={updateForm} options={metadata.categorical_options.fuel} />
                <SelectField label="Drivetrain" name="drive" value={form.drive} onChange={updateForm} options={metadata.categorical_options.drive} />
                <SelectField label="Engine Cylinders" name="cylinders" value={form.cylinders} onChange={updateForm} options={metadata.categorical_options.cylinders} />
              </InputGroup>
              <InputGroup title="Condition & History">
                <SelectField label="Vehicle Condition" name="condition" value={form.condition} onChange={updateForm} options={metadata.categorical_options.condition} />
                <SelectField label="Title Status" name="title_status" value={form.title_status} onChange={updateForm} options={metadata.categorical_options.title_status} />
                <SelectField label="Exterior Color" name="paint_color" value={form.paint_color} onChange={updateForm} options={metadata.categorical_options.paint_color} />
                <SelectField label="Seller Type" name="seller_type" value={form.seller_type} onChange={updateForm} options={metadata.categorical_options.seller_type} />
              </InputGroup>
              <details className="advanced-parameters">
                <summary>Advanced Listing Details <span>+</span></summary>
                <label className="field"><span>Image Count</span><input className="text-input" name="image_count" type="number" min="0" value={form.image_count} onChange={updateForm} /></label>
                <ToggleField label="Delivery Available" name="delivery_available" checked={form.delivery_available === 1} onChange={updateForm} />
                <ToggleField label="Odometer Broken" name="odometer_broken" checked={form.odometer_broken === 1} onChange={updateForm} />
                <ToggleField label="Odometer Rolled Over" name="odometer_rolled_over" checked={form.odometer_rolled_over === 1} onChange={updateForm} />
              </details>
            </form>
          </aside>

          <section className="output-canvas" aria-live="polite">
            {simulationError && <div className="notice error-notice">{simulationError}</div>}
            <div className="dual-prediction-grid">
              <div className="valuation-card">
                <div className="valuation-header">
                  <div>
                    <p className="eyebrow">ESTIMATED MARKET VALUE</p>
                    <div className="price-line"><strong className="tabular-nums">{money(estimate)}</strong>{loadingSimulation && <span className="loading-indicator">Updating…</span>}</div>
                  </div>
                  {delta != null && <span className={`delta-badge ${delta < 0 ? "negative" : "positive"}`}>{delta < 0 ? "↓" : "↑"} {money(Math.abs(delta))} from previous estimate</span>}
                </div>
                <div className="valuation-footer">
                  <div className="confidence"><span title="Estimated range based on test-data mean absolute error, not a statistical confidence interval.">Estimated Price Range</span><b className="tabular-nums">{simulation ? `${money(simulation.valuation.confidence_range.min)} — ${money(simulation.valuation.confidence_range.max)}` : "—"}</b></div>
                  <div className="location-basis"><span className="location-icon">⌖</span><span>{simulation?.valuation.location_basis === "matched_listings"
                    ? `Based on ${number(simulation.valuation.comparable_count)} comparable listings in the U.S.`
                    : "Based on a U.S. national baseline"}</span></div>
                </div>
                {simulation?.valuation?.model_name && (
                  <div className="model-meta-strip">
                    <span>Model: <b>{simulation.valuation.model_name}</b></span>
                    {simulation.valuation.mae_test != null && <span>MAE uji: <b>{money(simulation.valuation.mae_test)}</b></span>}
                  </div>
                )}
              </div>

              <ClassificationCard classification={classification} loading={loadingSimulation} />
            </div>

            <div className="deal-card">
              <div><p className="eyebrow">ASKING PRICE ANALYSIS</p><h2>Compare asking price against estimated market value</h2></div>
              <label className="asking-input"><span>$</span><input aria-label="Asking price" type="number" min="0" placeholder="Enter asking price" value={askingPrice} onChange={(event) => setAskingPrice(event.target.value)} /></label>
              {deal && <span className={`deal-result ${deal.tone}`}><b>{deal.label}</b><small>{money(Math.abs(deal.difference))} {deal.difference >= 0 ? "below" : "above"} estimate</small></span>}
            </div>

            <div className="chart-grid">
              <ChartCard title="Vehicle Depreciation Trend" subtitle="Estimated value over vehicle age">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={simulation?.simulation_curves.age_depreciation ?? []} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                    <CartesianGrid stroke="var(--color-chart-grid)" vertical={false} />
                    <XAxis dataKey="age" interval={1} tickLine={false} axisLine={false} label={{ value: "Vehicle Age (years)", position: "insideBottom", offset: -2 }} />
                    <YAxis tickFormatter={(value) => `$${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} width={52} />
                    <Tooltip formatter={(value) => [money(value), "Estimated Value"]} labelFormatter={(value) => `Vehicle Age: ${value} years`} />
                    <Line type="monotone" dataKey="predicted_price" stroke="var(--color-primary)" strokeWidth={3} dot={false} activeDot={{ r: 5 }} />
                    {simulation && <ReferenceDot x={metadata.reference_year - form.year} y={simulation.valuation.estimated_price} r={5} fill="var(--color-primary)" stroke="var(--color-surface)" />}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>
              <ChartCard title="Mileage Impact Analysis" subtitle="Estimated value by mileage">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={simulation?.simulation_curves.odometer_sensitivity ?? []} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                    <CartesianGrid stroke="var(--color-chart-grid)" vertical={false} />
                    <XAxis dataKey="odometer" tickFormatter={(value) => number(value)} tickLine={false} axisLine={false} label={{ value: "Mileage (miles)", position: "insideBottom", offset: -2 }} />
                    <YAxis tickFormatter={(value) => `$${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} width={52} />
                    <Tooltip formatter={(value) => [money(value), "Estimated Value"]} labelFormatter={(value) => `Mileage: ${number(value)} miles`} />
                    <Line type="monotone" dataKey="predicted_price" stroke="var(--color-chart-secondary)" strokeWidth={3} dot={false} activeDot={{ r: 5 }} />
                    {simulation && <ReferenceDot x={form.odometer} y={estimate} r={5} fill="var(--color-chart-secondary)" stroke="var(--color-surface)" />}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>
            </div>
            {simulation?.market_recommendations?.available === true && <ComparableSection recommendations={simulation.market_recommendations} />}
          </section>
        </div>
      )}

      {metadata && tab === "market" && (
        <section className="market-page">
          <div className="market-heading"><div><p className="eyebrow">HISTORICAL MARKET ANALYSIS</p><h1>Used Car Market Overview</h1></div><div className="market-heading-actions"><span className="dataset-badge">UNITED STATES LISTINGS · {number(market?.kpis.total_clean_listings)} CLEAN-TITLE RECORDS</span><button className="reset-market" onClick={() => setMarketFilters({ manufacturer: "", state: "", min_year: 1990, max_year: metadata.numeric_ranges.year.max, body_type: "" })}>Reset Filters</button></div></div>
          <div className="market-filters">
            <SelectField label="Make" name="manufacturer" value={marketFilters.manufacturer} onChange={(event) => setMarketFilters((current) => ({ ...current, manufacturer: event.target.value }))} options={metadata.manufacturers} includeAll />
            <SelectField label="Body Style" name="body_type" value={marketFilters.body_type} onChange={(event) => setMarketFilters((current) => ({ ...current, body_type: event.target.value }))} options={metadata.categorical_options.type} includeAll />
            <SelectField label="State" name="state" value={marketFilters.state} onChange={(event) => setMarketFilters((current) => ({ ...current, state: event.target.value }))} options={metadata.states} includeAll />
            <div className="field year-range"><span>Model Year Range</span><div><input aria-label="Minimum model year" type="number" min="1990" max="2026" value={marketFilters.min_year} onChange={(event) => setMarketFilters((current) => ({ ...current, min_year: event.target.value }))} /><span>to</span><input aria-label="Maximum model year" type="number" min="1990" max="2026" value={marketFilters.max_year} onChange={(event) => setMarketFilters((current) => ({ ...current, max_year: event.target.value }))} /></div></div>
          </div>
          {marketError && <div className="notice error-notice">{marketError}</div>}
          {loadingMarket && <p className="market-loading">Updating market data…</p>}
          <div className="kpi-grid">
            <MetricCard label="Clean-Title Listings" value={number(market?.kpis.total_clean_listings)} detail="Matching the active filters" />
            <MetricCard label="Median Listing Price" value={money(market?.kpis.median_market_price)} detail="From filtered listings" />
            <MetricCard label="Average Mileage" value={market?.kpis.average_odometer == null ? "—" : `${number(market.kpis.average_odometer)} miles`} detail="Across filtered listings" />
            <MetricCard label="Average Vehicle Age" value={market?.kpis.average_vehicle_age == null ? "—" : `${market.kpis.average_vehicle_age} years`} detail="Based on model year" />
          </div>
          <div className="market-chart-grid">
            <ChartCard title="Geographic Price Distribution" subtitle="Median listing price by State">
              {market?.state_summary?.length > 0
                ? <StatePriceMap states={market.state_summary} />
                : <EmptyChart loading={loadingMarket} />}
            </ChartCard>
            <ChartCard title="Pricing by Vehicle Condition" subtitle="Median listing price and listing volume">
              {market?.condition_distribution?.length > 0
                ? <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={market?.condition_distribution ?? []} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke="var(--color-chart-grid)" vertical={false} />
                  <XAxis dataKey="name" tickFormatter={(value) => optionLabel("condition", value)} tickLine={false} axisLine={false} />
                  <YAxis yAxisId="price" tickFormatter={(value) => `$${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} width={52} />
                  <YAxis yAxisId="listings" orientation="right" tickLine={false} axisLine={false} width={40} />
                  <Tooltip formatter={(value, name) => [name === "median_price" ? money(value) : number(value), name === "median_price" ? "Median Listing Price" : "Listing Volume"]} />
                  <Bar yAxisId="price" dataKey="median_price" fill="var(--color-primary)" radius={[4, 4, 0, 0]} />
                  <Line yAxisId="listings" dataKey="listings" stroke="var(--color-chart-positive)" strokeWidth={2} dot={{ r: 3 }} />
                </ComposedChart>
                </ResponsiveContainer>
                : <EmptyChart loading={loadingMarket} />}
            </ChartCard>
            <ChartCard title="Pricing by Body Style" subtitle="Median listing price for each body style">
              {market?.body_type_distribution?.length > 0
                ? <ResponsiveContainer width="100%" height="100%">
                <BarChart data={market?.body_type_distribution ?? []} layout="vertical" margin={{ top: 4, right: 20, bottom: 4, left: 12 }}>
                  <CartesianGrid stroke="var(--color-chart-grid)" horizontal={false} />
                  <XAxis type="number" tickFormatter={(value) => `$${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} />
                  <YAxis type="category" dataKey="name" tickFormatter={(value) => optionLabel("type", value)} tickLine={false} axisLine={false} width={76} />
                  <Tooltip formatter={(value, name, props) => [money(value), "Median Listing Price"]} />
                  <Bar dataKey="median_price" fill="var(--color-chart-secondary)" radius={[0, 4, 4, 0]} />
                </BarChart>
                </ResponsiveContainer>
                : <EmptyChart loading={loadingMarket} />}
            </ChartCard>
            <ChartCard title="Top 10 Vehicle Makes" subtitle="Listing count and average listing price">
              {market?.top_manufacturers?.length > 0
                ? <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={market?.top_manufacturers ?? []} margin={{ top: 8, right: 10, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke="var(--color-chart-grid)" vertical={false} />
                  <XAxis dataKey="manufacturer" tickFormatter={(value) => optionLabel("manufacturer", value)} tickLine={false} axisLine={false} interval={0} angle={-20} textAnchor="end" height={45} />
                  <YAxis yAxisId="volume" tickFormatter={(value) => `${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} width={48} />
                  <YAxis yAxisId="price" orientation="right" tickFormatter={(value) => `$${Math.round(value / 1000)}K`} tickLine={false} axisLine={false} width={52} />
                  <Tooltip formatter={(value, name) => [name === "average_price" ? money(value) : number(value), name === "average_price" ? "Average Listing Price" : "Listing Count"]} />
                  <Bar yAxisId="volume" dataKey="listings" fill="var(--color-chart-neutral)" radius={[4, 4, 0, 0]} />
                  <Line yAxisId="price" dataKey="average_price" stroke="var(--color-primary)" strokeWidth={3} dot={{ r: 3 }} />
                </ComposedChart>
                </ResponsiveContainer>
                : <EmptyChart loading={loadingMarket} />}
            </ChartCard>
          </div>
        </section>
      )}
      <footer className="footer"><span>AutoValue</span><span>{tab === "market"
        ? "Market data is provided for analytical purposes only. Listing prices may differ from actual transaction prices."
        : "Market data is provided for analytical purposes only. Vehicle valuations are estimates and do not guarantee actual transaction prices."}</span></footer>
    </main>
  );
}

function InputGroup({ title, children }) {
  return <section className="input-group"><h2>{title}</h2><div className="field-grid">{children}</div></section>;
}

function SelectField({ label, options, searchable = false, includeAll = false, ...props }) {
  const sortedOptions = [...options];
  return (
    <label className="field">
      <span>{label}</span>
      {searchable
        ? <input className="text-input" list={`${props.name}-options`} {...props} />
        : <select className="text-input" {...props}>{includeAll && <option value="">All</option>}{sortedOptions.map((option) => <option key={option} value={option}>{props.name === "state" ? String(option).toUpperCase() : optionLabel(props.name, option)}</option>)}</select>}
      {searchable && <datalist id={`${props.name}-options`}>{sortedOptions.map((option) => <option key={option} value={option} />)}</datalist>}
    </label>
  );
}

function ToggleField({ label, ...props }) {
  return <label className="toggle-field"><span>{label}</span><input type="checkbox" {...props} /><i /></label>;
}

function ChartCard({ title, subtitle, children }) {
  return <article className="chart-card"><div className="chart-heading"><div><h2>{title}</h2><p>{subtitle}</p></div><span className="chart-menu">•••</span></div><div className="chart-body">{children}</div></article>;
}

function MetricCard({ label, value, detail }) {
  return <article className="metric-card"><p>{label}</p><strong className="tabular-nums">{value ?? "—"}</strong><span>{detail}</span></article>;
}

function EmptyChart({ loading }) {
  return <div className="empty-chart">{loading ? "Loading market data…" : "No listings match the active filters."}</div>;
}

function ComparableSection({ recommendations }) {
  const points = recommendations.listings.filter((listing) => Number.isFinite(listing.lat) && Number.isFinite(listing.long));
  return <section className="comparables">
    <div className="section-heading"><div><p className="eyebrow">MARKET COMPARABLES</p><h2>Comparable Listings</h2></div><span>{number(recommendations.total_matches)} comparable listings</span></div>
    <div className="comparables-grid">
      <div className="listing-map"><MapContainer center={[39.8283, -98.5795]} zoom={3} scrollWheelZoom={false} zoomControl={false}>
        <ZoomControl zoomInText="+" zoomOutText="−" zoomInTitle="Zoom in" zoomOutTitle="Zoom out" />
        <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        {points.map((listing, index) => <CircleMarker key={`${listing.state}-${listing.year}-${index}`} center={[listing.lat, listing.long]} radius={7} pathOptions={{ color: "#e52d27", fillColor: "#8e0e00", fillOpacity: 0.8 }}><Popup>{stateName(listing.state)} · {listing.year}<br />{number(listing.odometer)} miles · {optionLabel("condition", listing.condition)}<br />Asking Price {money(listing.actual_price)} · Estimated Value {money(listing.predicted_price)}</Popup></CircleMarker>)}
      </MapContainer></div>
      <div className="table-wrap"><table><thead><tr><th>State</th><th>Model Year</th><th>Mileage</th><th>Asking Price</th><th>Estimated Value</th><th>Price Difference</th></tr></thead><tbody>
        {recommendations.listings.slice(0, 10).map((listing, index) => <tr key={`${listing.state}-${listing.year}-${index}`}><td>{stateName(listing.state)}</td><td>{listing.year}</td><td>{number(listing.odometer)}</td><td>{money(listing.actual_price)}</td><td>{money(listing.predicted_price)}</td><td className={listing.actual_price - listing.predicted_price > 0 ? "price-up" : "price-down"}>{money(listing.actual_price - listing.predicted_price)}</td></tr>)}
      </tbody></table></div>
    </div>
  </section>;
}

function StatePriceMap({ states }) {
  const validStates = states.filter((item) => Number.isFinite(item.lat) && Number.isFinite(item.long));
  const prices = states.map((item) => item.median_price);
  const min = Math.min(...prices);
  const max = Math.max(...prices);
  const colorFor = (price) => {
    const ratio = max === min ? 0.5 : (price - min) / (max - min);
    const darkRed = [142, 14, 0];
    const brightRed = [229, 45, 39];
    const channels = darkRed.map((start, index) => Math.round(start + (brightRed[index] - start) * ratio));
    return `rgb(${channels.join(" ")})`;
  };
  return <div className="state-map">
    <MapContainer center={[39.8283, -98.5795]} zoom={3} scrollWheelZoom={false} zoomControl={false}>
      <ZoomControl zoomInText="+" zoomOutText="−" zoomInTitle="Zoom in" zoomOutTitle="Zoom out" />
      <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
      {validStates.map((item) => <CircleMarker key={item.state} center={[item.lat, item.long]} radius={Math.min(16, 5 + Math.sqrt(item.listings / 2500))} pathOptions={{ color: colorFor(item.median_price), fillColor: colorFor(item.median_price), fillOpacity: 0.8, weight: 1.5 }}><Popup>{stateName(item.state)}<br />Median Listing Price {money(item.median_price)}<br />{number(item.listings)} listings</Popup></CircleMarker>)}
    </MapContainer>
    <div className="map-legend"><span>Lower median</span><i /><span>Higher median</span></div>
  </div>;
}

const tierMeta = {
  murah: { label: "Budget", tone: "cheap", range: (q1) => `≤ ${money(q1 ?? 7500)}` },
  menengah: { label: "Mid-Range", tone: "mid", range: (q1, q2) => `${money(q1 ?? 7500)} – ${money(q2 ?? 16233)}` },
  mahal: { label: "Premium", tone: "expensive", range: (_q1, q2) => `> ${money(q2 ?? 16233)}` },
};

function ClassificationCard({ classification, loading }) {
  const predicted = classification?.predicted_class?.toLowerCase();
  const meta = predicted ? tierMeta[predicted] ?? { label: predicted, tone: "mid", range: () => "—" } : null;
  const q1 = classification?.thresholds?.q1;
  const q2 = classification?.thresholds?.q2;
  const probabilities = classification?.probabilities ?? {};
  const orderedLabels = ["murah", "menengah", "mahal"];

  return (
    <div className="classification-card">
      <div className="valuation-header">
        <div>
          <p className="eyebrow">MARKET PRICE SEGMENT</p>
          <div className="tier-line">
            {meta ? (
              <span className={`tier-badge ${meta.tone}`}>{meta.label}</span>
            ) : (
              <span className="tier-empty">—</span>
            )}
            {meta && <span className="tier-range">{meta.range(q1, q2)}</span>}
            {loading && <span className="loading-indicator">Updating…</span>}
          </div>
        </div>
      </div>

      <div className="prob-list">
        {orderedLabels.map((key) => {
          const prob = probabilities[key];
          const pct = prob != null ? Math.round(prob * 100) : 0;
          const itemMeta = tierMeta[key];
          return (
            <div key={key} className={`prob-row ${predicted === key ? "is-active" : ""}`}>
              <div className="prob-label">
                <span>{itemMeta.label}</span>
                <b className="tabular-nums">{prob != null ? `${pct}%` : "—"}</b>
              </div>
              <div className="prob-track">
                <div className={`prob-fill ${itemMeta.tone}`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {classification?.model_name && (
        <div className="model-meta-strip">
          <span>Model: <b>{classification.model_name}</b></span>
          {classification.accuracy_test != null && (
            <span>Classification Accuracy: <b>{(classification.accuracy_test * 100).toFixed(1)}%</b></span>
          )}
        </div>
      )}
    </div>
  );
}
