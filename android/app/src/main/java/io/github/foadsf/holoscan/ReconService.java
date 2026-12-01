package io.github.foadsf.holoscan;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import java.util.Locale;

/**
 * Foreground service held while reconstructions are queued or running. The work itself stays on ScanActivity's
 * recon thread; this service only keeps the process in the {@code foreground} cpuset (and the CPU awake) when the
 * phone locks. Without it, Android moves the app behind the keyguard into the {@code background} cpuset (on the
 * SM-N950F CPUs 0-1, two little cores), which the native big-core pinning cannot leave: BA ran 251 s locked
 * against 42 s unlocked on st3. Shows an ongoing notification with the run, stage and overall progress.
 */
public class ReconService extends Service {
    private static final String CHANNEL = "recon";
    private static final int NOTIFICATION_ID = 1;
    private static final String EXTRA_TEXT = "text", EXTRA_PERMILLE = "permille";

    private PowerManager.WakeLock wake;

    /** Starts the service (or updates its notification). Must be called while the app may start one (UI visible). */
    static void begin(Context c, String text) {
        Intent i = new Intent(c, ReconService.class).putExtra(EXTRA_TEXT, text).putExtra(EXTRA_PERMILLE, -1);
        try {
            if (Build.VERSION.SDK_INT >= 26) c.startForegroundService(i);
            else c.startService(i);
        } catch (RuntimeException e) { // e.g. a start from the background on API 31+: run without it
            android.util.Log.w("HoloScan", "recon foreground service not started", e);
        }
    }

    /** Updates the notification of a running service; a no-op when it is not running. */
    static void progress(Context c, String text, double fraction) {
        if (!running) return;
        NotificationManager nm = (NotificationManager) c.getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) nm.notify(NOTIFICATION_ID, build(c, text, (int) Math.round(1000 * Math.max(0, Math.min(1, fraction)))));
    }

    /** Stops the service once the recon queue is empty. */
    static void end(Context c) {
        c.stopService(new Intent(c, ReconService.class));
    }

    private static volatile boolean running;

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        String text = intent == null ? null : intent.getStringExtra(EXTRA_TEXT);
        Notification n = build(this, text == null ? "reconstructing" : text, -1);
        if (Build.VERSION.SDK_INT >= 35) {
            startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING);
        } else if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, n);
        }
        running = true;
        if (wake == null) {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "holoscan:recon");
                wake.setReferenceCounted(false);
                wake.acquire(6 * 3600 * 1000L); // bounded: a hung run must not hold the CPU awake for ever
            }
        }
        return START_NOT_STICKY; // the queue lives in the activity: a restarted service would have nothing to hold
    }

    /** API 35+ calls this when a mediaProcessing service passes its 6 h budget. */
    @Override public void onTimeout(int startId, int fgsType) {
        stopSelf();
    }

    @Override public void onDestroy() {
        running = false;
        if (wake != null && wake.isHeld()) wake.release();
        wake = null;
        super.onDestroy();
    }

    @Override public IBinder onBind(Intent intent) {
        return null;
    }

    @SuppressWarnings("deprecation")
    private static Notification build(Context c, String text, int permille) {
        Notification.Builder b;
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationManager nm = (NotificationManager) c.getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null && nm.getNotificationChannel(CHANNEL) == null) {
                NotificationChannel ch = new NotificationChannel(CHANNEL, "Reconstruction", NotificationManager.IMPORTANCE_LOW);
                ch.setDescription("Progress of on-phone reconstructions");
                nm.createNotificationChannel(ch);
            }
            b = new Notification.Builder(c, CHANNEL);
        } else {
            b = new Notification.Builder(c).setPriority(Notification.PRIORITY_LOW);
        }
        Intent open = new Intent(c, ScanActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        int pf = Build.VERSION.SDK_INT >= 23 ? PendingIntent.FLAG_IMMUTABLE : 0;
        b.setSmallIcon(android.R.drawable.stat_sys_upload)
                .setContentTitle("HoloScan reconstruction")
                .setContentText(text)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(PendingIntent.getActivity(c, 0, open, pf));
        if (permille >= 0) {
            b.setProgress(1000, permille, false).setSubText(String.format(Locale.US, "%.0f %%", permille / 10.0));
        } else {
            b.setProgress(0, 0, true);
        }
        if (Build.VERSION.SDK_INT >= 31) b.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE);
        return b.build();
    }
}
