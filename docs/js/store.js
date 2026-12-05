// Browser persistence and file helpers.

const STORAGE_KEY = 'driftingagent.web.models.v1';

export function loadSavedModels() {
  const empty = { ga: null, clone: null, imported: [] };
  try {
    if (typeof localStorage === 'undefined') return empty;
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return empty;
    const data = JSON.parse(raw);
    return {
      ga: data.ga && data.ga.model ? data.ga : null,
      clone: data.clone && data.clone.model ? data.clone : null,
      imported: Array.isArray(data.imported)
        ? data.imported.filter((entry) => entry && entry.model)
        : [],
    };
  } catch {
    return empty;
  }
}

export function saveSavedModels(saved) {
  try {
    if (typeof localStorage === 'undefined') return false;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
    return true;
  } catch {
    return false;
  }
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error || new Error('Could not read the file.'));
    reader.readAsText(file);
  });
}

export function downloadJSON(name, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${name}.json`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
