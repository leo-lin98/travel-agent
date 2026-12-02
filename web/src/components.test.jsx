import { renderToString } from "react-dom/server";
import { expect, test } from "vitest";

import { LastResult } from "./components.jsx";

const clarification = { kind: "clarification", message: "m", questions: [{ question: "Where?" }] };

test("loosened lines are shown with the result", () => {
  const lastResult = {
    result: clarification,
    estimate_labels: {},
    loosened: ["Budget limit removed (was JPY 3000)."],
  };
  const html = renderToString(<LastResult lastResult={lastResult} request={undefined} />);
  expect(html).toContain('aria-label="Changes to your request"');
  expect(html).toContain("Budget limit removed (was JPY 3000).");
  expect(html).toContain("Where?");
});

test("no changes list is shown when nothing was loosened", () => {
  const lastResult = { result: clarification, estimate_labels: {}, loosened: [] };
  const html = renderToString(<LastResult lastResult={lastResult} request={undefined} />);
  expect(html).not.toContain("Changes to your request");
});
