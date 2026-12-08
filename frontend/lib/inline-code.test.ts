import { describe, expect, it } from "vitest";

import { parseInlineCode } from "./inline-code";

describe("parseInlineCode", () => {
  it("returns a single text segment when there are no backticks", () => {
    expect(parseInlineCode("Complaint Type describes the problem.")).toEqual([
      { kind: "text", value: "Complaint Type describes the problem." },
    ]);
  });

  it("returns no segments for empty text", () => {
    expect(parseInlineCode("")).toEqual([]);
  });

  it("turns a paired span into code", () => {
    expect(
      parseInlineCode("`complaint_type` is the broad, agency-defined first level"),
    ).toEqual([
      { kind: "code", value: "complaint_type" },
      { kind: "text", value: " is the broad, agency-defined first level" },
    ]);
  });

  it("handles multiple spans and section titles", () => {
    expect(parseInlineCode("`agency`, and `agency_name`")).toEqual([
      { kind: "code", value: "agency" },
      { kind: "text", value: ", and " },
      { kind: "code", value: "agency_name" },
    ]);
    expect(parseInlineCode("Problem / Complaint Type (`complaint_type`)")).toEqual([
      { kind: "text", value: "Problem / Complaint Type (" },
      { kind: "code", value: "complaint_type" },
      { kind: "text", value: ")" },
    ]);
  });

  it("keeps an unpaired backtick literal", () => {
    expect(parseInlineCode("Use `agency to filter.")).toEqual([
      { kind: "text", value: "Use `agency to filter." },
    ]);
    expect(parseInlineCode("`a` then `b")).toEqual([
      { kind: "code", value: "a" },
      { kind: "text", value: " then `b" },
    ]);
  });

  it("keeps empty and whitespace-only pairs literal without shifting later pairs", () => {
    expect(parseInlineCode("Empty `` stays.")).toEqual([
      { kind: "text", value: "Empty `` stays." },
    ]);
    expect(parseInlineCode("` ` then `agency`")).toEqual([
      { kind: "text", value: "` ` then " },
      { kind: "code", value: "agency" },
    ]);
  });

  it("keeps a pair spanning a line break literal", () => {
    expect(parseInlineCode("`one\ntwo` and `three`")).toEqual([
      { kind: "text", value: "`one\ntwo` and " },
      { kind: "code", value: "three" },
    ]);
  });

  it("leaves citation markers as plain text", () => {
    expect(parseInlineCode("`complaint_type` is defined [1] and `agency` [2].")).toEqual([
      { kind: "code", value: "complaint_type" },
      { kind: "text", value: " is defined [1] and " },
      { kind: "code", value: "agency" },
      { kind: "text", value: " [2]." },
    ]);
    expect(parseInlineCode("See [1], [2] and [3].")).toEqual([
      { kind: "text", value: "See [1], [2] and [3]." },
    ]);
  });

  it("never captures a citation marker inside code", () => {
    expect(parseInlineCode("`see [1]` and `agency`")).toEqual([
      { kind: "text", value: "`see [1]` and " },
      { kind: "code", value: "agency" },
    ]);
  });

  it("treats markup inside backticks as code text, not HTML", () => {
    expect(parseInlineCode("`<img src=x onerror=alert(1)>`")).toEqual([
      { kind: "code", value: "<img src=x onerror=alert(1)>" },
    ]);
  });

  it("preserves every character outside the backtick delimiters", () => {
    const text = "Fields `agency`, `agency_name` [1]; unpaired ` stays.";
    const rebuilt = parseInlineCode(text)
      .map((segment) => (segment.kind === "code" ? `\`${segment.value}\`` : segment.value))
      .join("");
    expect(rebuilt).toBe(text);
  });
});
