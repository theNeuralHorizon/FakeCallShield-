package com.fakecallshield.app

import android.app.NotificationManager
import android.app.role.RoleManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Build
import android.util.Log
import androidx.localbroadcastmanager.content.LocalBroadcastManager
import com.facebook.react.bridge.*
import com.facebook.react.modules.core.DeviceEventManagerModule

class CallScreeningModule(reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    companion object {
        private const val TAG = "CallScreeningModule"
    }

    private var receiver: BroadcastReceiver? = null

    override fun getName(): String = "CallScreeningModule"

    override fun initialize() {
        super.initialize()
        registerReceiver()
    }

    override fun invalidate() {
        unregisterReceiver()
        super.invalidate()
    }

    @ReactMethod
    fun syncTrustedContacts(phoneNumbers: ReadableArray, nameMap: ReadableMap) {
        try {
            val prefs = reactApplicationContext.getSharedPreferences(
                FakeCallScreeningService.PREFS_NAME, Context.MODE_PRIVATE)
            val editor = prefs.edit()
            val numberSet = mutableSetOf<String>()
            for (i in 0 until phoneNumbers.size()) {
                phoneNumbers.getString(i)?.let { numberSet.add(it) }
            }
            editor.putStringSet(FakeCallScreeningService.KEY_TRUSTED_NUMBERS, numberSet)
            val jsonBuilder = StringBuilder("{")
            val iterator = nameMap.keySetIterator()
            var first = true
            while (iterator.hasNextKey()) {
                val key = iterator.nextKey()
                val value = nameMap.getString(key) ?: ""
                if (!first) jsonBuilder.append(",")
                jsonBuilder.append("\"$key\":\"$value\"")
                first = false
            }
            jsonBuilder.append("}")
            editor.putString("trusted_names_json", jsonBuilder.toString())
            editor.apply()
        } catch (e: Exception) { Log.e(TAG, "Error syncing contacts", e) }
    }

    @ReactMethod
    fun setMonitoring(enabled: Boolean) {
        reactApplicationContext.getSharedPreferences(FakeCallScreeningService.PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putBoolean(FakeCallScreeningService.KEY_MONITORING, enabled).apply()
    }

    // False when the user blocked the app's notifications or only the spoofed call warnings.
    @ReactMethod
    fun canShowWarnings(promise: Promise) {
        try {
            val manager = reactApplicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            val channelOn = Build.VERSION.SDK_INT < Build.VERSION_CODES.O ||
                manager.getNotificationChannel(FakeCallScreeningService.WARNING_CHANNEL)
                    ?.importance != NotificationManager.IMPORTANCE_NONE
            promise.resolve(manager.areNotificationsEnabled() && channelOn)
        } catch (e: Exception) { promise.resolve(false) }
    }

    @ReactMethod
    fun requestCallScreeningRole(promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) { promise.resolve("unsupported"); return }
        try {
            val roleManager = reactApplicationContext.getSystemService(Context.ROLE_SERVICE) as RoleManager
            if (roleManager.isRoleHeld(RoleManager.ROLE_CALL_SCREENING)) { promise.resolve("granted"); return }
            val intent = roleManager.createRequestRoleIntent(RoleManager.ROLE_CALL_SCREENING)
            currentActivity?.startActivityForResult(intent, 9001)
            promise.resolve("requested")
        } catch (e: Exception) { promise.resolve("error") }
    }

    @ReactMethod
    fun isCallScreeningEnabled(promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) { promise.resolve(false); return }
        try {
            val roleManager = reactApplicationContext.getSystemService(Context.ROLE_SERVICE) as RoleManager
            promise.resolve(roleManager.isRoleHeld(RoleManager.ROLE_CALL_SCREENING))
        } catch (e: Exception) { promise.resolve(false) }
    }

    @ReactMethod
    fun getScreeningStatus(promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) { promise.resolve("unsupported"); return }
        try {
            val roleManager = reactApplicationContext.getSystemService(Context.ROLE_SERVICE) as RoleManager
            promise.resolve(if (roleManager.isRoleHeld(RoleManager.ROLE_CALL_SCREENING)) "active" else "inactive")
        } catch (e: Exception) { promise.resolve("error") }
    }

    private fun registerReceiver() {
        receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context?, intent: Intent?) {
                if (intent?.action == FakeCallScreeningService.ACTION_CALL_SCREENED) {
                    val params = Arguments.createMap().apply {
                        putString("phoneNumber", intent.getStringExtra(FakeCallScreeningService.EXTRA_PHONE_NUMBER) ?: "")
                        putString("contactName", intent.getStringExtra(FakeCallScreeningService.EXTRA_CONTACT_NAME) ?: "")
                        putBoolean("isContactMatch", intent.getBooleanExtra(FakeCallScreeningService.EXTRA_IS_CONTACT_MATCH, false))
                        putString("verificationStatus", intent.getStringExtra(FakeCallScreeningService.EXTRA_VERIFICATION_STATUS) ?: "NOT_VERIFIED")
                        putString("riskLevel", intent.getStringExtra(FakeCallScreeningService.EXTRA_RISK_LEVEL) ?: "LOW")
                        putDouble("timestamp", intent.getLongExtra(FakeCallScreeningService.EXTRA_TIMESTAMP, 0).toDouble())
                    }
                    sendEvent("onCallScreened", params)
                }
            }
        }
        LocalBroadcastManager.getInstance(reactApplicationContext)
            .registerReceiver(receiver!!, IntentFilter(FakeCallScreeningService.ACTION_CALL_SCREENED))
    }

    private fun unregisterReceiver() {
        receiver?.let { LocalBroadcastManager.getInstance(reactApplicationContext).unregisterReceiver(it) }
        receiver = null
    }

    private fun sendEvent(eventName: String, params: WritableMap) {
        try {
            reactApplicationContext.getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                .emit(eventName, params)
        } catch (e: Exception) { Log.e(TAG, "Error sending event", e) }
    }
}
