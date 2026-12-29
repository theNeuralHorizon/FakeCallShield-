package com.fakecallshield.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import android.telecom.Call
import android.telecom.CallScreeningService
import android.util.Log
import androidx.localbroadcastmanager.content.LocalBroadcastManager

class FakeCallScreeningService : CallScreeningService() {

    companion object {
        private const val TAG = "FakeCallScreening"
        const val PREFS_NAME = "fakecall_screening"
        const val KEY_TRUSTED_NUMBERS = "trusted_numbers"
        const val KEY_MONITORING = "monitoring_enabled"
        const val WARNING_CHANNEL = "spoofed_calls"
        const val ACTION_CALL_SCREENED = "com.fakecallshield.CALL_SCREENED"
        const val EXTRA_PHONE_NUMBER = "phone_number"
        const val EXTRA_CONTACT_NAME = "contact_name"
        const val EXTRA_IS_CONTACT_MATCH = "is_contact_match"
        const val EXTRA_IS_TRUSTED = "is_trusted"
        const val EXTRA_VERIFICATION_STATUS = "verification_status"
        const val EXTRA_RISK_LEVEL = "risk_level"
        const val EXTRA_TIMESTAMP = "timestamp"
    }

    override fun onScreenCall(callDetails: Call.Details) {
        try {
            val phoneNumber = callDetails.handle?.schemeSpecificPart ?: ""
            if (phoneNumber.isEmpty()) { respondAllow(callDetails); return }

            val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            // Android keeps calling this service after monitoring is switched off in the app.
            if (!prefs.getBoolean(KEY_MONITORING, true)) { respondAllow(callDetails); return }

            val normalized = normalizeNumber(phoneNumber)
            val verificationStatus = getVerificationStatus(callDetails)

            val trustedSet = prefs.getStringSet(KEY_TRUSTED_NUMBERS, emptySet()) ?: emptySet()
            val contactNameMap = loadContactNameMap(prefs)

            val isContactMatch = trustedSet.any { matchNumbers(it, normalized) }
            val contactName = if (isContactMatch) {
                contactNameMap.entries.firstOrNull { matchNumbers(it.key, normalized) }?.value
            } else null

            val riskLevel = assessRisk(verificationStatus, isContactMatch)

            val intent = Intent(ACTION_CALL_SCREENED).apply {
                putExtra(EXTRA_PHONE_NUMBER, phoneNumber)
                putExtra(EXTRA_CONTACT_NAME, contactName ?: "")
                putExtra(EXTRA_IS_CONTACT_MATCH, isContactMatch)
                putExtra(EXTRA_IS_TRUSTED, isContactMatch)
                putExtra(EXTRA_VERIFICATION_STATUS, verificationStatus)
                putExtra(EXTRA_RISK_LEVEL, riskLevel)
                putExtra(EXTRA_TIMESTAMP, System.currentTimeMillis())
            }
            LocalBroadcastManager.getInstance(this).sendBroadcast(intent)
            if (riskLevel == "SPOOFED") warn(phoneNumber, contactName)
            respondAllow(callDetails)
        } catch (e: Exception) {
            Log.e(TAG, "Error screening call", e)
            respondAllow(callDetails)
        }
    }

    // The broadcast above only reaches a running app, so the warning must not depend on it.
    private fun warn(phoneNumber: String, contactName: String?) {
        // Carriers' check results exist from Android 11, so this never skips a real warning.
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        manager.createNotificationChannel(NotificationChannel(
            WARNING_CHANNEL, "Spoofed call warnings", NotificationManager.IMPORTANCE_HIGH))
        val name = if (contactName.isNullOrBlank()) "a trusted contact" else contactName
        val text = "The carrier could not confirm that $phoneNumber is really calling. " +
            "Hang up and call $name back yourself."
        val openApp = packageManager.getLaunchIntentForPackage(packageName)?.let {
            PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE)
        }
        // One notification per number: a repeated call replaces its own warning only.
        manager.notify(phoneNumber, 1, Notification.Builder(this, WARNING_CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_warning)
            .setContentTitle("This may not be $name")
            .setContentText(text)
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setContentIntent(openApp)
            .setAutoCancel(true)
            .build())
    }

    private fun getVerificationStatus(callDetails: Call.Details): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return "NOT_VERIFIED"
        return try {
            when (callDetails.callerNumberVerificationStatus) {
                android.telecom.Connection.VERIFICATION_STATUS_PASSED -> "PASSED"
                android.telecom.Connection.VERIFICATION_STATUS_FAILED -> "FAILED"
                else -> "NOT_VERIFIED"
            }
        } catch (e: Exception) { "NOT_VERIFIED" }
    }

    private fun assessRisk(verificationStatus: String, isContactMatch: Boolean): String {
        if (isContactMatch && verificationStatus == "FAILED") return "SPOOFED"
        if (isContactMatch && verificationStatus == "NOT_VERIFIED") return "HIGH"
        if (!isContactMatch && verificationStatus == "FAILED") return "MEDIUM"
        if (isContactMatch && verificationStatus == "PASSED") return "SAFE"
        return "LOW"
    }

    private fun respondAllow(callDetails: Call.Details) {
        respondToCall(callDetails, CallResponse.Builder()
            .setDisallowCall(false).setRejectCall(false)
            .setSilenceCall(false).setSkipCallLog(false)
            .setSkipNotification(false).build())
    }

    private fun normalizeNumber(raw: String): String {
        var digits = raw.replace(Regex("[^0-9]"), "")
        if (digits.startsWith("91") && digits.length == 12) digits = digits.substring(2)
        if (digits.startsWith("1") && digits.length == 11) digits = digits.substring(1)
        return digits
    }

    private fun matchNumbers(a: String, b: String): Boolean {
        val na = if (a.length > 10) a.takeLast(10) else a
        val nb = if (b.length > 10) b.takeLast(10) else b
        return na == nb
    }

    private fun loadContactNameMap(prefs: android.content.SharedPreferences): Map<String, String> {
        val json = prefs.getString("trusted_names_json", "{}") ?: "{}"
        return try {
            val map = mutableMapOf<String, String>()
            val cleaned = json.trim().removePrefix("{").removeSuffix("}")
            if (cleaned.isNotBlank()) {
                cleaned.split(",").forEach { pair ->
                    val parts = pair.split(":")
                    if (parts.size == 2) {
                        map[parts[0].trim().removeSurrounding("\"")] = parts[1].trim().removeSurrounding("\"")
                    }
                }
            }
            map
        } catch (e: Exception) { emptyMap() }
    }
}
