// plugins/withCallScreening.js
// Expo config plugin that adds CallScreeningService declaration
// and required permissions to AndroidManifest.xml.
// This ensures `npx expo prebuild` preserves our native changes.

const { withAndroidManifest } = require('@expo/config-plugins');

function addCallScreeningService(config) {
  return withAndroidManifest(config, async (config) => {
    const manifest = config.modResults;
    const app = manifest.manifest.application?.[0];
    if (!app) return config;

    // Check if service already exists
    const services = app.service ?? [];
    const exists = services.some(
      (s) => s.$?.['android:name'] === '.FakeCallScreeningService'
    );

    if (!exists) {
      services.push({
        $: {
          'android:name': '.FakeCallScreeningService',
          'android:permission': 'android.permission.BIND_SCREENING_SERVICE',
          'android:exported': 'true',
        },
        'intent-filter': [
          {
            action: [
              {
                $: {
                  'android:name': 'android.telecom.CallScreeningService',
                },
              },
            ],
          },
        ],
      });
      app.service = services;
    }

    // Ensure permissions are present
    const permissions = manifest.manifest['uses-permission'] ?? [];
    const requiredPermissions = [
      'android.permission.READ_CONTACTS',
      'android.permission.READ_PHONE_STATE',
      'android.permission.POST_NOTIFICATIONS',
    ];

    for (const perm of requiredPermissions) {
      const hasIt = permissions.some(
        (p) => p.$?.['android:name'] === perm
      );
      if (!hasIt) {
        permissions.push({
          $: { 'android:name': perm },
        });
      }
    }
    manifest.manifest['uses-permission'] = permissions;

    return config;
  });
}

module.exports = addCallScreeningService;
