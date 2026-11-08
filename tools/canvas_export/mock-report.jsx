// Static HTML stand-ins for the cursor/canvas components the performance reports use. Only these:
// a canvas that imports another component fails to bundle until a stand-in is added here.
import * as React from "react";

export const useState = React.useState;
export const useMemo = React.useMemo;
export const useRef = React.useRef;
export const useEffect = React.useEffect;

const alignMap = { start: "flex-start", center: "center", end: "flex-end", stretch: "stretch" };

export function Stack({ children, gap = 0, style }) {
  return <div className="stack" style={{ display: "flex", flexDirection: "column", gap, ...style }}>{children}</div>;
}

export function Row({ children, gap = 0, align, justify, wrap, style }) {
  return (
    <div
      className="row"
      style={{
        display: "flex",
        flexDirection: "row",
        gap,
        alignItems: alignMap[align] || "flex-start",
        justifyContent: justify,
        flexWrap: wrap ? "wrap" : "nowrap",
        ...style,
      }}
    >
      {children}
    </div>
  );
}

export function Grid({ children, columns, gap = 0, align, style }) {
  const tpl = typeof columns === "number" ? `repeat(${columns}, minmax(0, 1fr))` : columns;
  return (
    <div className="grid" style={{ display: "grid", gridTemplateColumns: tpl, gap, alignItems: alignMap[align] || "start", ...style }}>
      {children}
    </div>
  );
}

export const H1 = ({ children }) => <h1>{children}</h1>;
export const H2 = ({ children }) => <h2>{children}</h2>;
export const H3 = ({ children }) => <h3>{children}</h3>;

export function Text({ children, tone = "primary", size = "body", weight, style }) {
  return (
    <p className={`text tone-${tone} size-${size}`} style={{ fontWeight: weight === "bold" ? 700 : weight === "semibold" ? 600 : undefined, ...style }}>
      {children}
    </p>
  );
}

export function Stat({ value, label, tone }) {
  return (
    <div className={`stat${tone ? " stat-" + tone : ""}`}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}

export function Callout({ children, tone = "info", title }) {
  return (
    <div className={`callout callout-${tone}`}>
      {title ? <div className="callout-title">{title}</div> : null}
      <div>{children}</div>
    </div>
  );
}

export function Table({ headers, rows, columnAlign = [], rowTone = [] }) {
  return (
    <table className={[rows.length <= 6 ? "small" : "", `cols-${headers.length}`].join(" ").trim()}>
      <thead>
        <tr>
          {headers.map((h, i) => (
            <th key={i} style={{ textAlign: columnAlign[i] || "left" }}>{h}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, ri) => (
          <tr key={ri} className={rowTone[ri] ? `tone-${rowTone[ri]}` : undefined}>
            {r.map((c, ci) => (
              <td
                key={ci}
                style={{ textAlign: columnAlign[ci] || "left", whiteSpace: columnAlign[ci] === "right" ? "nowrap" : undefined }}
              >
                {c}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export const Divider = () => <hr />;

export function BarChart({ categories, series, valueSuffix = "" }) {
  const data = series[0].data;
  const max = Math.max(...data);
  return (
    <div className="bars">
      {categories.map((c, i) => (
        <div className="bar-row" key={i}>
          <div className="bar-label">{c}</div>
          <div className="bar-track">
            <div className="bar" style={{ width: `${(85 * data[i]) / max}%` }} />
            <span className="bar-value">{data[i]}{valueSuffix}</span>
          </div>
        </div>
      ))}
    </div>
  );
}
