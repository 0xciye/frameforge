/**
 * Shortens a filesystem path from the middle while preserving the root prefix
 * and the trailing folder/file names so Windows paths stay readable left-to-right.
 */
export function shortenMiddlePath(path: string, maxLength = 42): string {
  if (path.length <= maxLength) return path;
  const separator = path.includes("\\") ? "\\" : "/";
  const parts = path.split(/[\\/]+/).filter(Boolean);
  const rootMatch = path.match(/^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/][^\\/]+[\\/]|\/)/);
  const root = rootMatch ? rootMatch[0] : "";

  if (parts.length >= 3) {
    const tail2 = parts.slice(-2).join(separator);
    const prefix = root ? `${root}…${separator}` : `…${separator}`;
    if (prefix.length + tail2.length <= maxLength) {
      return `${prefix}${tail2}`;
    }
  }
  if (parts.length >= 2) {
    const tail1 = parts[parts.length - 1];
    const prefix = root ? `${root}…${separator}` : `…${separator}`;
    if (prefix.length + tail1.length <= maxLength) {
      return `${prefix}${tail1}`;
    }
  }
  return shortenMiddleText(path, maxLength);
}

/** Shortens a single filename or label from the middle so its suffix/index remains visible. */
export function shortenMiddleText(text: string, maxLength = 28): string {
  if (text.length <= maxLength) return text;
  if (maxLength <= 3) return text.slice(0, maxLength);
  const tailLength = Math.max(4, Math.floor((maxLength - 1) * 0.55));
  const headLength = Math.max(1, maxLength - 1 - tailLength);
  return `${text.slice(0, headLength)}…${text.slice(text.length - tailLength)}`;
}
