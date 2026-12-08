import { Fragment } from "react";

import { parseInlineCode } from "@/lib/inline-code";

/** Render backtick-delimited spans as <code>; everything else stays plain text. */
export function InlineCodeText({ text }: { text: string }) {
  return (
    <>
      {parseInlineCode(text).map((segment, index) =>
        segment.kind === "code" ? (
          <code className="inline-code" key={index}>
            {segment.value}
          </code>
        ) : (
          <Fragment key={index}>{segment.value}</Fragment>
        ),
      )}
    </>
  );
}
