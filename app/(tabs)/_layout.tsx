// app/(tabs)/_layout.tsx
import { Tabs } from 'expo-router';
import { View, Text } from 'react-native';
import { theme } from '../../constants/theme';

function TabIcon({ name, focused }: { name: string; focused: boolean }) {
  const icons: Record<string, string> = {
    index:    '◎',
    contacts: '◇',
    history:  '◑',
    settings: '◈',
  };
  return (
    <View style={{ alignItems: 'center', gap: 2 }}>
      <Text style={{
        fontSize:  focused ? 22 : 18,
        color:     focused ? theme.colors.accent : theme.colors.textMuted,
        lineHeight: 24,
      }}>
        {icons[name] ?? '○'}
      </Text>
    </View>
  );
}

export default function TabsLayout() {
  return (
    <Tabs
      screenOptions={{
        headerShown:      false,
        tabBarStyle: {
          backgroundColor:  theme.colors.bgDeep,
          borderTopColor:   theme.colors.border,
          borderTopWidth:   1,
          height:           64,
          paddingBottom:    10,
          paddingTop:       8,
        },
        tabBarActiveTintColor:   theme.colors.accent,
        tabBarInactiveTintColor: theme.colors.textMuted,
        tabBarLabelStyle: {
          fontFamily: theme.fonts.mono,
          fontSize:   9,
          letterSpacing: 1.5,
          textTransform: 'uppercase',
        },
      }}
    >
      <Tabs.Screen
        name="index"
        options={{
          title: 'DETECT',
          tabBarIcon: ({ focused }) => <TabIcon name="index" focused={focused} />,
        }}
      />
      <Tabs.Screen
        name="contacts"
        options={{
          title: 'CONTACTS',
          tabBarIcon: ({ focused }) => <TabIcon name="contacts" focused={focused} />,
        }}
      />
      <Tabs.Screen
        name="history"
        options={{
          title: 'HISTORY',
          tabBarIcon: ({ focused }) => <TabIcon name="history" focused={focused} />,
        }}
      />
      <Tabs.Screen
        name="settings"
        options={{
          title: 'SETTINGS',
          tabBarIcon: ({ focused }) => <TabIcon name="settings" focused={focused} />,
        }}
      />
    </Tabs>
  );
}
