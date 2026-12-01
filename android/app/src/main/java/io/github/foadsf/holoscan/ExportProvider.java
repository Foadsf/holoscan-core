package io.github.foadsf.holoscan;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;

/**
 * Read-only share of the app's own scan outputs (meshes, point clouds, captures, reports) with the app the user
 * picks in the share sheet, via a temporary read grant. No androidx: a minimal FileProvider equivalent that only
 * serves files under the app's files directory. Not exported; access exists only through granted URIs.
 * content://io.github.foadsf.holoscan.exports/<path relative to the files dir>
 */
public final class ExportProvider extends ContentProvider {
    static final String AUTHORITY = "io.github.foadsf.holoscan.exports";

    static Uri uriFor(File root, File f) throws IOException {
        String rel = relative(root, f);
        if (rel == null) throw new IOException(f + " is outside " + root);
        return new Uri.Builder().scheme("content").authority(AUTHORITY).encodedPath("/" + Uri.encode(rel, "/")).build();
    }

    /** f's path relative to root, or null if f is not inside root (after resolving links and ".."). */
    static String relative(File root, File f) throws IOException {
        String r = root.getCanonicalPath(), p = f.getCanonicalPath();
        if (!p.startsWith(r + File.separator)) return null;
        return p.substring(r.length() + 1);
    }

    static File filesRoot(Context c) {
        File d = c.getExternalFilesDir(null);
        return d != null ? d : c.getFilesDir();
    }

    static String mimeFor(String name) {
        String n = name.toLowerCase(java.util.Locale.US);
        if (n.endsWith(".glb")) return "model/gltf-binary";
        if (n.endsWith(".ply")) return "application/octet-stream";
        if (n.endsWith(".stl")) return "model/stl";
        if (n.endsWith(".step") || n.endsWith(".stp")) return "model/step";
        if (n.endsWith(".json")) return "application/json";
        if (n.endsWith(".tum") || n.endsWith(".txt")) return "text/plain";
        return "application/octet-stream";
    }

    private File resolve(Uri uri) throws FileNotFoundException {
        String path = uri.getPath();
        if (path == null || getContext() == null) throw new FileNotFoundException(String.valueOf(uri));
        File root = filesRoot(getContext());
        File f = new File(root, path);
        try {
            if (relative(root, f) == null || !f.isFile()) throw new FileNotFoundException(String.valueOf(uri));
        } catch (IOException e) {
            throw new FileNotFoundException(e.toString());
        }
        return f;
    }

    @Override public boolean onCreate() { return true; }

    @Override public String getType(Uri uri) {
        String p = uri.getLastPathSegment();
        return p == null ? "application/octet-stream" : mimeFor(p);
    }

    @Override public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        if (!"r".equals(mode)) throw new SecurityException("read-only");
        return ParcelFileDescriptor.open(resolve(uri), ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override public Cursor query(Uri uri, String[] projection, String sel, String[] args, String sort) {
        File f;
        try {
            f = resolve(uri);
        } catch (FileNotFoundException e) {
            return null;
        }
        String[] cols = projection != null ? projection : new String[] {OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE};
        MatrixCursor c = new MatrixCursor(cols, 1);
        Object[] row = new Object[cols.length];
        for (int i = 0; i < cols.length; i++) {
            if (OpenableColumns.DISPLAY_NAME.equals(cols[i])) row[i] = f.getName();
            else if (OpenableColumns.SIZE.equals(cols[i])) row[i] = f.length();
        }
        c.addRow(row);
        return c;
    }

    @Override public Uri insert(Uri uri, ContentValues v) { throw new UnsupportedOperationException("read-only"); }

    @Override public int delete(Uri uri, String s, String[] a) { throw new UnsupportedOperationException("read-only"); }

    @Override public int update(Uri uri, ContentValues v, String s, String[] a) {
        throw new UnsupportedOperationException("read-only");
    }
}
