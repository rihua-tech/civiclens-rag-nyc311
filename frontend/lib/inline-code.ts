export type InlineSegment =
  | { kind: "text"; value: string }
  | { kind: "code"; value: string };

const CITATION_MARKER = /\[\d+\]/;

function isValidCodeContent(content: string): boolean {
  return (
    content.trim().length > 0 &&
    !content.includes("\n") &&
    !CITATION_MARKER.test(content)
  );
}

/**
 * Split text into plain-text and inline-code segments.
 *
 * Backticks pair strictly left to right. A pair becomes code only when its
 * content is non-empty, single-line, and contains no citation marker such as
 * [1]; otherwise the pair and its content stay literal, so markers always
 * remain plain text. An unpaired trailing backtick stays literal.
 * The output is data for React to render as text nodes; no HTML is produced.
 */
export function parseInlineCode(text: string): InlineSegment[] {
  const segments: InlineSegment[] = [];
  let buffer = "";
  let index = 0;

  const flush = () => {
    if (buffer) {
      segments.push({ kind: "text", value: buffer });
      buffer = "";
    }
  };

  while (index < text.length) {
    const open = text.indexOf("`", index);
    if (open === -1) {
      buffer += text.slice(index);
      break;
    }

    buffer += text.slice(index, open);
    const close = text.indexOf("`", open + 1);
    if (close === -1) {
      buffer += text.slice(open);
      break;
    }

    const content = text.slice(open + 1, close);
    if (isValidCodeContent(content)) {
      flush();
      segments.push({ kind: "code", value: content });
    } else {
      buffer += text.slice(open, close + 1);
    }
    index = close + 1;
  }

  flush();
  return segments;
}
