// Static HTML stand-ins for the cursor/canvas components the architecture canvas uses. Only these:
// a canvas that imports another component fails to bundle until a stand-in is added here.
import * as React from "react";

export const useState = React.useState;
export const useMemo = React.useMemo;
export const useRef = React.useRef;
export const useEffect = React.useEffect;

export function useCanvasState(_key, init) {
  return React.useState(init);
}

const THEME = {
  bg: { editor: "#ffffff", chrome: "#f6f8fa", elevated: "#ffffff" },
  text: { primary: "#1f2328", secondary: "#57606a", tertiary: "#6e7781", quaternary: "#8c959f", link: "#0969da", onAccent: "#ffffff" },
  stroke: { primary: "#8c959f", secondary: "#afb8c1", tertiary: "#d0d7de", focused: "#0969da" },
  fill: { primary: "#d0d7de", secondary: "#e6eaef", tertiary: "#eef1f4", quaternary: "#f6f8fa" },
  accent: { primary: "#0969da", control: "#0969da", controlHover: "#0550ae" },
};

export function useHostTheme() {
  return THEME;
}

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

export function Pill({ children, active }) {
  return <span className={`pill${active ? " active" : ""}`}>{children}</span>;
}

export function Callout({ children, tone = "info", title }) {
  return (
    <div className={`callout callout-${tone}`}>
      {title ? <div className="callout-title">{title}</div> : null}
      <div>{children}</div>
    </div>
  );
}

export function Table({ headers, rows, columnAlign = [], rowTone = [], striped }) {
  return (
    <table className={[striped ? "striped" : "", `cols-${headers.length}`].join(" ").trim()}>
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
