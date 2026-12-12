//
//  Settings.m
//  SponsorBlock
//
//  Created by s s on 2026/5/4.
//

#include "Tweaks.h"
#include "../Settings/NJSettingDefine.h"
#include "../UI/NJSponsorBlockSettingViewController.h"
#include "../Settings/NJSponsorBlockSettings.h"

@interface NJSettingSkullViewModel : NSObject

/// 业务id
@property (nonatomic, copy) NSString *bizId;
/// cell重利用Id
@property (nonatomic, copy) NSString *cellId;
/// 标题
@property (nonatomic, copy) NSString *title;
/// 副标题
@property (nonatomic, copy) NSString *subTitle;


- (instancetype)initWithBizId:(NSString *)bizId
                       cellId:(NSString *)cellId
                        title:(NSString *)title;

@end

@interface NJSettingBizHandler : NSObject

/// 设置vc
@property (nonatomic, weak) UIViewController *settingViewController;

/// 处理业务
/// - Parameter viewModel: 数据
- (void)handleBizWithViewModel:(NJSettingSkullViewModel *)viewModel;
@end

@interface FLEXManager : NSObject
+ (instancetype)sharedManager;
- (void)showExplorer;
@end

void (*orig_NJSettingBizHandler_handleBizWithViewModel)(NJSettingBizHandler* self, SEL sel, NJSettingSkullViewModel* viewModel) = nil;
void hook_NJSettingBizHandler_handleBizWithViewModel(NJSettingBizHandler* self, SEL sel, NJSettingSkullViewModel* viewModel) {
    if ([[viewModel bizId] isEqualToString:NJ_SPONSOR_BLOCK_SETTING_PAGE_BIZ_ID]) {
        NJSponsorBlockSettingViewController *settingVC = [[NJSponsorBlockSettingViewController alloc] init];
        [self.settingViewController.navigationController pushViewController:settingVC animated:YES];
        return;
    } else if ([[viewModel bizId] isEqualToString:NJ_OPEN_FLEX_BIZ_ID]) {
        [[PrivClass(FLEXManager) sharedManager] showExplorer];
    }
    orig_NJSettingBizHandler_handleBizWithViewModel(self, sel, viewModel);
}


@interface NJSettingSectionHeaderViewModel : NSObject
@property NSString* title;
@property BOOL hideTitle;
@property double height;

@end

@interface NJSettingSectionFooterViewModel : NSObject
@property NSString* title;
@property BOOL hideTitle;
@property double height;

@end

@interface NJSettingSectionViewModel : NSObject

@property NSArray* cellViewModels;
@property NJSettingSectionHeaderViewModel* headerViewModel;
@property NJSettingSectionFooterViewModel* footerViewModel;

@end

@interface NJSettingInjectDataProvider : NSObject

/// 要注入的数据
- (NSArray<NJSettingSectionViewModel *> *)settingDatas;

@end


NSArray<NJSettingSectionViewModel *>* (*orig_NJSettingInjectDataProvider_settingDatas)(NJSettingInjectDataProvider* self, SEL sel) = nil;
NSArray<NJSettingSectionViewModel *>* hook_NJSettingInjectDataProvider_settingDatas(NJSettingInjectDataProvider* self, SEL sel) {
    NSMutableArray* datas = [orig_NJSettingInjectDataProvider_settingDatas(self, sel) mutableCopy];
    
    NJSettingSectionViewModel* sectionVM = [[PrivClass(NJSettingSectionViewModel) alloc] init];
    
    NJSettingSectionHeaderViewModel* headerVM = [[PrivClass(NJSettingSectionHeaderViewModel) alloc] init];
    headerVM.title = @"SponsorBlock";
    headerVM.height = 27.0;
    headerVM.hideTitle = NO;

    NJSettingSectionFooterViewModel* footerVM = [[PrivClass(NJSettingSectionFooterViewModel) alloc] init];
    footerVM.height = 4.0;
    
    sectionVM.headerViewModel = headerVM;
    sectionVM.footerViewModel = footerVM;
    
    NSMutableArray* settings = [NSMutableArray new];
    
    NJSettingSkullViewModel *smodel = [[PrivClass(NJSettingSkullViewModel) alloc] initWithBizId:NJ_SPONSOR_BLOCK_SETTING_PAGE_BIZ_ID
                                                                                 cellId:NJ_ARROW_CELL_ID
                                                                                  title:@"SponsorBlock"];
    smodel.subTitle = [NJSponsorBlockSettings enabled] ? @"已启用" : @"已关闭";

    [settings addObject:smodel];
    
    
    if(PrivClass(FLEXManager)) {
        NJSettingSkullViewModel *smodel2 = [[PrivClass(NJSettingSkullViewModel) alloc] initWithBizId:NJ_OPEN_FLEX_BIZ_ID
                                                                                     cellId:NJ_ARROW_CELL_ID
                                                                                      title:@"Open FLEX tool"];
        [settings addObject:smodel2];
    }
    
    sectionVM.cellViewModels = settings.copy;
    [datas insertObject:sectionVM atIndex:datas.count - 1];
    return [datas copy];
}

void initSettingsHooks(void) {
    JRSwizzleInstanceMethod(objc_getClass("NJSettingBizHandler"), @selector(handleBizWithViewModel:),
                            (IMP)hook_NJSettingBizHandler_handleBizWithViewModel,
                            (IMP*)&orig_NJSettingBizHandler_handleBizWithViewModel);
    
    JRSwizzleInstanceMethod(objc_getClass("NJSettingInjectDataProvider"), @selector(settingDatas),
                            (IMP)hook_NJSettingInjectDataProvider_settingDatas,
                            (IMP*)&orig_NJSettingInjectDataProvider_settingDatas);
    
}
